"""Mesh extraction with per-triangle provenance, for tiled stitching.

``flexible_dual_grid_to_mesh_owned`` is vendored from ComfyUI's
``comfy/ldm/trellis2/vae.py`` with one addition: it also reports which
voxel emitted each triangle, which the stitcher needs to deduplicate geometry
across overlapping windows. ``decode_shape_with_provenance`` drives a
``FlexiDualGridVaeDecoder`` through the same forward path the native node
uses, but returns the final-stage coords alongside each mesh so tiles can be
mapped back into one global frame.
"""

import torch
import torch.nn.functional as F

from comfy.ldm.trellis2.flexgemm import TorchHashMap
from comfy.ldm.trellis2.vae import SparseUnetVaeDecoder


def flexible_dual_grid_to_mesh_owned(
    coords,
    dual_vertices,
    intersected_flag,
    split_weight,
    aabb,
    grid_size,
):
    device = coords.device
    edge_neighbor_voxel_offset = torch.tensor([
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
    ], dtype=torch.int, device=device).unsqueeze(0)
    quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=device)
    quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=device)

    aabb = torch.tensor(aabb, dtype=torch.float32, device=device)

    if isinstance(grid_size, int):
        grid_size = [grid_size] * 3
    grid_size = torch.tensor(grid_size, dtype=torch.int32, device=device)
    voxel_size = (aabb[1] - aabb[0]) / grid_size

    N = dual_vertices.shape[0]
    H, D = int(grid_size[1].item()), int(grid_size[2].item())
    flat_keys = coords[:, 0].long() * (H * D)
    flat_keys.add_(coords[:, 1].long() * D)
    flat_keys.add_(coords[:, 2].long())
    values = torch.arange(N, dtype=torch.int32, device=device)
    torch_hashmap = TorchHashMap(flat_keys, values)

    n_idx, axis_idx = intersected_flag.nonzero(as_tuple=True)
    offsets_per_axis = edge_neighbor_voxel_offset[0]
    connected_voxel = coords[n_idx].unsqueeze(1) + offsets_per_axis[axis_idx]
    M = connected_voxel.shape[0]
    cv = connected_voxel.reshape(-1, 3)
    conn_flat = cv[:, 0].long() * (H * D)
    conn_flat.add_(cv[:, 1].long() * D)
    conn_flat.add_(cv[:, 2].long())

    conn_indices = torch_hashmap.lookup_flat(conn_flat).reshape(M, 4).int()
    connected_voxel_valid = (conn_indices >= 0).all(dim=1)
    quad_indices = conn_indices[connected_voxel_valid].int()

    mesh_vertices = coords.float()
    mesh_vertices.add_(dual_vertices).mul_(voxel_size).add_(aabb[0].reshape(1, 3))
    if split_weight is None:
        atempt_triangles_0 = quad_indices[:, quad_split_1]
        normals0 = torch.cross(mesh_vertices[atempt_triangles_0[:, 1]] - mesh_vertices[atempt_triangles_0[:, 0]], mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 0]])
        normals1 = torch.cross(mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 1]], mesh_vertices[atempt_triangles_0[:, 3]] - mesh_vertices[atempt_triangles_0[:, 1]])
        align0 = (normals0 * normals1).sum(dim=1, keepdim=True).abs()
        atempt_triangles_1 = quad_indices[:, quad_split_2]
        normals0 = torch.cross(mesh_vertices[atempt_triangles_1[:, 1]] - mesh_vertices[atempt_triangles_1[:, 0]], mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 0]])
        normals1 = torch.cross(mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 1]], mesh_vertices[atempt_triangles_1[:, 3]] - mesh_vertices[atempt_triangles_1[:, 1]])
        align1 = (normals0 * normals1).sum(dim=1, keepdim=True).abs()
        mesh_triangles = torch.where(align0 > align1, atempt_triangles_0, atempt_triangles_1).reshape(-1, 3)
    else:
        split_weight_ws = split_weight[quad_indices]
        split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
        split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
        mesh_triangles = torch.where(
            split_weight_ws_02 > split_weight_ws_13,
            quad_indices[:, quad_split_1],
            quad_indices[:, quad_split_2]
        ).reshape(-1, 3)

    # Row index into `coords` of the emitting voxel per triangle; each quad
    # expands to two adjacent triangles. A vertex's source voxel is simply its
    # row in `coords`.
    owners = n_idx[connected_voxel_valid].repeat_interleave(2, dim=0)
    return mesh_vertices, mesh_triangles, owners


def decode_shape_with_provenance(shape_dec, slat, resolution):
    """Run a FlexiDualGridVaeDecoder and return per-batch-item
    ``(vertices, triangles, owner_rows, final_coords)`` tuples plus the
    per-stage subdivisions, mirroring the native decode path."""
    shape_dec.set_resolution(resolution)
    h, subs = SparseUnetVaeDecoder.forward(shape_dec, slat, return_subs=True)

    results = []
    vertices = h.replace((1 + 2 * shape_dec.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - shape_dec.voxel_margin)
    intersected = h.replace(h.feats[..., 3:6] > 0)
    quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
    for v, i, q in zip(vertices, intersected, quad_lerp):
        built = flexible_dual_grid_to_mesh_owned(
            v.coords[:, 1:], v.feats, i.feats, q.feats,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            grid_size=resolution,
        )
        results.append((*built, v.coords))
    return results, subs
