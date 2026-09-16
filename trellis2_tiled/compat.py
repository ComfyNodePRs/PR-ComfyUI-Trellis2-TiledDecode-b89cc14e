"""Runtime compatibility shims for stock ComfyUI's Trellis2 VAE classes.

Two behaviours are needed by tiled decoding:

1. ``SparseChannel2Spatial`` consumes subdivision guides positionally. Tiled
   decoding produces guides whose rows are ordered per window, so alignment
   must happen by coordinate key. Voxels without a guide entry predict no
   children. Aligned inputs (monolithic decoding) take a zero-overhead fast
   path, so behaviour for existing workflows is unchanged. Both entry points
   are covered: ``forward`` and ``_subdivision_plan`` (the latter is what the
   texture decoder's ``SparseResBlockC2S3d`` calls directly, bypassing
   ``forward``).

2. ``SparseTensor`` shape helpers crash on empty tensors (``max()`` on zero
   rows). A degenerate window can legitimately produce an empty intermediate
   stage; the guards make those propagate as empty tensors instead.

Both changes are strict supersets of stock behaviour, so the shims are
installed once at import time and left in place. If upstream ComfyUI ships
equivalent handling, the install becomes a no-op.
"""

import inspect

import torch


def _coord_key(coords, bound):
    k = coords[:, 0].long()
    for d in range(1, coords.shape[-1]):
        k = k * bound + coords[:, d].long()
    return k


def _aligned_channel2spatial_forward(self, x, subdivision=None):
    from comfy.ldm.trellis2.vae import SparseTensor

    DIM = x.coords.shape[-1] - 1

    if x.feats.shape[0] == 0:
        # A window whose parents all predict no children stays empty;
        # propagate the empty tensor instead of reshaping 0 elements.
        out = SparseTensor(
            torch.zeros(0, x.feats.shape[1] // (self.factor ** DIM), dtype=x.feats.dtype, device=x.feats.device),
            torch.empty(0, x.coords.shape[-1], dtype=x.coords.dtype, device=x.coords.device),
            None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // self.factor ** DIM]),
        )
        out._scale = tuple(s * self.factor for s in x._scale)
        return out

    cache = x.get_spatial_cache(f'channel2spatial_{self.factor}')
    if cache is None:
        if subdivision is None:
            raise ValueError('Cache not found. Provide subdivision tensor or pair SparseChannel2Spatial with SparseSpatial2Channel.')
        sub = subdivision.feats         # [N, self.factor ** DIM]
        if sub.shape[0] == 0:
            sub = torch.zeros((x.feats.shape[0], sub.shape[-1]), dtype=torch.bool, device=x.feats.device)
        elif sub.shape[0] != x.feats.shape[0] or not torch.equal(x.coords, subdivision.coords):
            bound = int(torch.maximum(x.coords.max(), subdivision.coords.max()).item()) + 1
            sk = _coord_key(subdivision.coords, bound)
            order = torch.argsort(sk)
            sk_sorted = sk[order]
            xk = _coord_key(x.coords, bound)
            pos = torch.searchsorted(sk_sorted, xk).clamp(max=max(sk_sorted.numel() - 1, 0))
            hit = (sk_sorted[pos] == xk) if sk_sorted.numel() else torch.zeros_like(xk, dtype=torch.bool)
            aligned = torch.zeros((x.feats.shape[0], sub.shape[-1]), dtype=sub.dtype, device=x.feats.device)
            aligned[hit] = sub[order[pos[hit]]].to(aligned.dtype)
            sub = aligned
        N_leaf = sub.sum(dim=-1)        # [N]
        subidx = sub.nonzero()[:, -1]
        new_coords = x.coords.clone().detach()
        new_coords[:, 1:] *= self.factor
        new_coords = torch.repeat_interleave(new_coords, N_leaf, dim=0, output_size=subidx.shape[0])
        for i in range(DIM):
            new_coords[:, i+1] += subidx // self.factor ** i % self.factor
        idx = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.device), N_leaf, dim=0, output_size=subidx.shape[0])
    else:
        new_coords, idx, subidx = cache

    x_feats = x.feats.reshape(x.feats.shape[0] * self.factor ** DIM, -1)
    new_feats = x_feats[idx * self.factor ** DIM + subidx]
    out = SparseTensor(
        new_feats,
        new_coords,
        None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // self.factor ** DIM]),
    )
    out._scale = tuple([s / self.factor for s in x._scale])
    if cache is not None:           # only keep cache when subdiv following it
        out._spatial_cache = dict(x._spatial_cache)
    return out


def _aligned_subdivision_plan(self, x, subdivision=None):
    DIM = x.coords.shape[-1] - 1
    F = self.factor ** DIM

    cache = x.get_spatial_cache(f'channel2spatial_{self.factor}')
    if cache is not None:
        new_coords, idx, subidx = cache
        flat_idx = idx * F + subidx
        return new_coords, flat_idx, True

    if subdivision is None:
        raise ValueError('Cache not found. Provide subdivision tensor or pair SparseChannel2Spatial with SparseSpatial2Channel.')

    if x.feats.shape[0] == 0:
        return (
            torch.empty(0, x.coords.shape[-1], dtype=x.coords.dtype, device=x.coords.device),
            torch.empty(0, dtype=torch.long, device=x.device),
            False,
        )

    sub = subdivision.feats         # [M, F]
    if sub.shape[0] == 0:
        sub = torch.zeros((x.feats.shape[0], sub.shape[-1] if sub.dim() > 1 else F),
                          dtype=torch.bool, device=x.feats.device)
    elif sub.shape[0] != x.feats.shape[0] or not torch.equal(x.coords, subdivision.coords):
        bound = int(torch.maximum(x.coords.max(), subdivision.coords.max()).item()) + 1
        sk = _coord_key(subdivision.coords, bound)
        order = torch.argsort(sk)
        sk_sorted = sk[order]
        xk = _coord_key(x.coords, bound)
        pos = torch.searchsorted(sk_sorted, xk).clamp(max=max(sk_sorted.numel() - 1, 0))
        hit = (sk_sorted[pos] == xk) if sk_sorted.numel() else torch.zeros_like(xk, dtype=torch.bool)
        aligned = torch.zeros((x.feats.shape[0], sub.shape[-1]), dtype=sub.dtype, device=x.feats.device)
        aligned[hit] = sub[order[pos[hit]]].to(aligned.dtype)
        sub = aligned

    flat_idx = sub.flatten().nonzero(as_tuple=True)[0]
    idx = torch.div(flat_idx, F, rounding_mode='floor')
    subidx = flat_idx.remainder(F)
    new_coords = x.coords[idx]
    new_coords[:, 1:] *= self.factor
    for i in range(DIM):
        new_coords[:, i+1] += subidx // self.factor ** i % self.factor
    return new_coords, flat_idx, False


def _empty_safe_cal_shape(self, feats, coords):
    if coords.shape[0] == 0:
        return torch.Size([0] + list(feats.shape[1:]))
    shape = []
    shape.append(coords[:, 0].max().item() + 1)
    shape.extend([*feats.shape[1:]])
    return torch.Size(shape)


def _empty_safe_cal_spatial_shape(self, coords):
    if coords.shape[0] == 0:
        return torch.Size([0] * (coords.shape[-1] - 1))
    return torch.Size((coords[:, 1:].max(0)[0] + 1).tolist())


_INSTALLED = False


def install():
    """Apply the shims. Idempotent; skips pieces upstream already handles."""
    global _INSTALLED
    if _INSTALLED:
        return
    from comfy.ldm.trellis2 import vae as t2v

    if not getattr(t2v.SparseChannel2Spatial.forward, "_trellis2_tiled_compat", False):
        def forward(self, x, subdivision=None):
            return _aligned_channel2spatial_forward(self, x, subdivision)
        forward._trellis2_tiled_compat = True
        t2v.SparseChannel2Spatial.forward = forward

    if not getattr(t2v.SparseChannel2Spatial._subdivision_plan, "_trellis2_tiled_compat", False):
        def _subdivision_plan(self, x, subdivision=None):
            return _aligned_subdivision_plan(self, x, subdivision)
        _subdivision_plan._trellis2_tiled_compat = True
        t2v.SparseChannel2Spatial._subdivision_plan = _subdivision_plan

    st = t2v.SparseTensor
    if "coords.shape[0] == 0" not in inspect.getsource(st._SparseTensor__cal_shape):
        st._SparseTensor__cal_shape = _empty_safe_cal_shape
    if "coords.shape[0] == 0" not in inspect.getsource(st._SparseTensor__cal_spatial_shape):
        st._SparseTensor__cal_spatial_shape = _empty_safe_cal_spatial_shape

    _INSTALLED = True
