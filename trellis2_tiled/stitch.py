"""Spatial windowing and mesh/guide stitching for tiled shape decoding."""

import itertools

import torch

from comfy import model_management
from comfy.ldm.trellis2.vae import SparseTensor
from comfy.utils import ProgressBar

from .provenance import decode_shape_with_provenance


def _axis_windows(size, tile, overlap):
    """Split [0, size) into decode windows whose cores partition the axis.

    Returns (start, stop, core_lo, core_hi) tuples: each window decodes with
    halo context but owns only its core, so every voxel has exactly one owner."""
    if tile >= size:
        return [(0, size, 0, size)]
    core = tile - 2 * overlap
    if core <= 0:
        raise ValueError("tile_overlap must be smaller than half of tile_size")
    edges = list(range(0, size + 1, core))
    if edges[-1] != size:
        edges.append(size)
    return [
        (max(0, lo - overlap), min(size, hi + overlap), lo, hi)
        for lo, hi in zip(edges, edges[1:])
    ]


def _core_mask(cells, win):
    return torch.stack([
        (cells[:, i] >= w[2]) & (cells[:, i] < w[3]) for i, w in enumerate(win)
    ], dim=0).all(dim=0)


def decode_shape_slat_tiled(shape_dec, feats, coords, resolution, vae_dtype, tile_size, tile_overlap):
    """Decode one sparse shape SLAT over spatial windows and stitch the results
    into a single mesh plus per-stage subdivisions.

    Windows overlap so boundary voxels decode with context, but only predictions
    owned by a window's core are kept (fine voxels grouped by their coarse
    ancestors). Cores are disjoint, so no vertex or face is ever emitted twice,
    and faces shared with a neighboring tile reference that tile's canonical
    dual vertices through the merged key table instead of re-emitting them from
    halo estimates. Subdivision guides are owned by the window whose core
    contains each cell's latent root voxel."""
    device = feats.device
    n_up = len(shape_dec.blocks) - 1
    shift = 1 << n_up
    spatial = coords[:, 1:].long()
    maxs = spatial.max(0).values.tolist()
    windows_per_axis = [_axis_windows(m + 1, tile_size, tile_overlap) for m in maxs]
    windows = list(itertools.product(*windows_per_axis))

    if len(windows) == 1:
        results, subs = decode_shape_with_provenance(
            shape_dec, SparseTensor(feats=feats, coords=coords).to(vae_dtype), resolution)
        return [(v, f) for v, f, o, c in results], subs

    bound = (max(maxs) + 1) * shift + 1

    def flat_code(keys):
        b, x, y, z = keys.unbind(-1)
        return ((b * bound + x) * bound + y) * bound + z

    bar = ProgressBar(len(windows))
    # Mesh parts accumulate in system RAM so the stitcher never competes with
    # decoder activations for VRAM; the caller moves meshes to CPU regardless.
    vpos_parts, vkey_parts, vown_parts = [], [], []
    vtile_parts, face_code_parts, fbatch_parts = [], [], []
    subs_parts = [[] for _ in range(n_up)]
    for win_idx, win in enumerate(windows):
        lo = torch.tensor([w[0] for w in win], device=device)
        hi = torch.tensor([w[1] for w in win], device=device)
        sel = ((spatial >= lo) & (spatial < hi)).all(-1)
        if sel.any():
            tcoords = coords[sel].clone()
            tcoords[:, 1:] = (spatial[sel] - lo).to(tcoords.dtype)
            results, tile_subs = decode_shape_with_provenance(
                shape_dec,
                SparseTensor(feats=feats[sel], coords=tcoords).to(vae_dtype),
                resolution,
            )
            lo_fine = lo.long() * shift
            # Iterating the decoded SparseTensor renumbers batch columns, but
            # mesh groups stay ordered by ascending original batch id.
            for batch_id, (verts, faces, owners, fcoords) in enumerate(results):
                if verts.shape[0] == 0:
                    continue
                fine = fcoords[:, 1:].long() + lo_fine
                keys = torch.cat(
                    [torch.full((fine.shape[0], 1), batch_id, device=device, dtype=torch.long), fine], dim=-1
                )
                codes = flat_code(keys)
                owned = _core_mask(fine >> n_up, win)
                keep = owned[owners.long()]
                # Vertices were built in the window-local frame; shift them back.
                vpos_parts.append((verts.float() + (lo_fine / resolution).to(verts.dtype)).cpu())
                vkey_parts.append(codes.cpu())
                vown_parts.append(owned.cpu())
                vtile_parts.append(torch.full((codes.shape[0],), win_idx, dtype=torch.int32))
                face_keys = keys[faces.long()[keep]]
                face_code_parts.append(flat_code(face_keys).cpu())
                fbatch_parts.append(torch.full((face_keys.shape[0],), batch_id, dtype=torch.int32))

            # Every stage-s cell descends from exactly one latent root voxel
            # r = p >> s; the window whose core contains r decoded it, so it
            # owns the entry. Cores partition the axis, so coverage is exact.
            for stage, sub in enumerate(tile_subs):
                sc = sub.coords
                sp = sc[:, 1:].long()
                root = torch.stack([
                    ((sp[:, ax] + (lo[ax].long() << stage)) >> stage)
                    for ax in range(3)
                ], dim=-1)
                smask = _core_mask(root, win)
                g = sc.clone()
                g[:, 1:] += (lo << stage).to(g.dtype)
                subs_parts[stage].append((sub.feats[smask], g[smask]))
            del results, tile_subs

        bar.update(1)

    vpos = torch.cat(vpos_parts)
    vpos_parts.clear()
    codes = torch.cat(vkey_parts)
    vkey_parts.clear()
    own = torch.cat(vown_parts)
    vown_parts.clear()
    vtile = torch.cat(vtile_parts)
    vtile_parts.clear()
    # Owned copies sort before halo copies of the same voxel.
    comp = (codes * 2 + (~own).long()) * len(windows) + vtile
    order = torch.argsort(comp)
    del comp
    sorted_codes = codes[order]
    first = torch.ones(sorted_codes.shape[0], dtype=torch.bool)
    first[1:] = sorted_codes[1:] != sorted_codes[:-1]
    del sorted_codes
    canon_idx = order[first]
    del order, first
    canon_idx = canon_idx[torch.argsort(codes[canon_idx])]
    canon_codes = codes[canon_idx]
    del codes
    verts_out = vpos[canon_idx]
    del vpos
    vert_batch = torch.div(canon_codes, bound ** 3, rounding_mode="floor")
    faces_out = torch.searchsorted(canon_codes, torch.cat(face_code_parts)).view(-1, 3)
    face_batch = torch.cat(fbatch_parts)

    mesh = []
    for batch_id in vert_batch.unique().tolist():
        vmask = vert_batch == batch_id
        fmask = face_batch == batch_id
        lut = torch.cumsum(vmask.to(torch.int64), dim=0) - 1
        mesh.append((verts_out[vmask], lut[faces_out[fmask]]))
    subs = [
        SparseTensor(feats=torch.cat([f for f, _ in parts]), coords=torch.cat([c for _, c in parts]))
        for parts in subs_parts
    ]
    return mesh, subs


def decode_tex_slat_tiled(txt_dec, feats, coords, guide_subs, vae_dtype, tile_size, tile_overlap):
    """Decode the sparse texture SLAT over spatial windows and stitch colors.

    Windows are cut from the coarse grid exactly like shape decoding. Every
    window receives the full merged subdivision guides; SparseChannel2Spatial
    aligns them by coordinate key, so windows keep global coordinates and no
    guide slicing or frame shifting is needed. A fine voxel decoded by several
    overlapping windows is kept once: the copy whose coarse root voxel lies in
    the window's core wins."""
    device = feats.device
    n_up = len(txt_dec.blocks) - 1
    shift = 1 << n_up
    guide_subs = [g.to(device) for g in guide_subs]
    spatial = coords[:, 1:].long()
    maxs = spatial.max(0).values.tolist()
    windows_per_axis = [_axis_windows(m + 1, tile_size, tile_overlap) for m in maxs]
    windows = list(itertools.product(*windows_per_axis))

    if len(windows) == 1:
        return txt_dec(SparseTensor(feats=feats, coords=coords).to(vae_dtype), guide_subs=guide_subs) * 0.5 + 0.5

    bound = ((max(maxs) + 1) << n_up) + 1

    def flat_code(c):
        k = c[:, 0].long()
        for d in range(1, 4):
            k = k * bound + c[:, d]
        return k

    bar = ProgressBar(len(windows))
    # Parts accumulate in system RAM; only the deduped result returns to VRAM.
    code_parts, feat_parts, own_parts, tile_parts = [], [], [], []
    for win_idx, win in enumerate(windows):
        lo = torch.tensor([w[0] for w in win], device=device)
        hi = torch.tensor([w[1] for w in win], device=device)
        sel = ((spatial >= lo) & (spatial < hi)).all(-1)
        if sel.any():
            out = txt_dec(
                SparseTensor(feats=feats[sel], coords=coords[sel]).to(vae_dtype),
                guide_subs=guide_subs,
            ) * 0.5 + 0.5
            if out.feats.shape[0] > 0:
                oc = out.coords.long()
                owned = _core_mask(oc[:, 1:] >> n_up, win)
                code_parts.append(flat_code(oc).cpu())
                feat_parts.append(out.feats.cpu())
                own_parts.append(owned.cpu())
                tile_parts.append(torch.full((oc.shape[0],), win_idx, dtype=torch.int32))
            del out
        bar.update(1)

    codes = torch.cat(code_parts)
    code_parts.clear()
    all_feats = torch.cat(feat_parts)
    feat_parts.clear()
    own = torch.cat(own_parts)
    own_parts.clear()
    vtile = torch.cat(tile_parts)
    tile_parts.clear()
    # Owned copies sort before halo copies of the same voxel.
    comp = (codes * 2 + (~own).long()) * len(windows) + vtile
    order = torch.argsort(comp)
    del comp
    sorted_codes = codes[order]
    first = torch.ones(sorted_codes.shape[0], dtype=torch.bool)
    first[1:] = sorted_codes[1:] != sorted_codes[:-1]
    del sorted_codes
    canon_idx = order[first]
    del order, first
    canon_idx = canon_idx[torch.argsort(codes[canon_idx])]
    canon_codes = codes[canon_idx]
    del codes
    feats_out = all_feats[canon_idx].to(device)
    del all_feats

    b = canon_codes // bound ** 3
    rem = canon_codes % bound ** 3
    x = rem // bound ** 2
    rem = rem % bound ** 2
    y = rem // bound
    z = rem % bound
    coords_out = torch.stack([b, x, y, z], dim=-1).to(coords.dtype).to(device)
    return SparseTensor(feats=feats_out, coords=coords_out)


def get_torch_device():
    return model_management.get_torch_device()
