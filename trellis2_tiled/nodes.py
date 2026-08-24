"""Drop-in tiled replacements for ComfyUI's native Trellis2 VAE decode nodes."""

from typing_extensions import override
import torch
from comfy_api.latest import ComfyExtension, IO, Types, io

import comfy.latent_formats
import comfy.model_management

from comfy_extras.nodes_mesh_postprocess import pack_variable_mesh_batch
from comfy.ldm.trellis2.vae import SparseTensor

from . import compat
from .stitch import decode_shape_slat_tiled, decode_tex_slat_tiled

ShapeSubdivides = io.Custom("SHAPE_SUBDIVIDES")

shape_slat_format = comfy.latent_formats.Trellis2ShapeSLAT()
tex_slat_format = comfy.latent_formats.Trellis2TexSLAT()


def _flatten_batched_sparse_latent(samples, coords, coord_counts):
    samples = samples.squeeze(-1).transpose(1, 2)
    if coord_counts is None:
        return samples.reshape(-1, samples.shape[-1]), coords

    counts = [int(count) for count in coord_counts.tolist()]
    batch_ids = coords[:, 0].to(torch.int64)
    order = torch.argsort(batch_ids, stable=True)
    sorted_coords = coords.index_select(0, order)
    items = []
    start = 0
    for i, count in enumerate(counts):
        items.append((samples[i][:count], sorted_coords[start:start + count]))
        start += count
    feats = torch.cat([f for f, _ in items], dim=0)
    cs = torch.cat([c for _, c in items], dim=0)
    return feats, cs


class Trellis2TiledShapeDecode(IO.ComfyNode):
    """Trellis2 shape SLAT -> mesh via VRAM-bounded spatial tiles.

    Drop-in replacement for VaeDecodeShapeTrellis: identical inputs/outputs,
    but the sparse decoder runs over overlapping windows and stitches one
    seamless mesh. tile_size=0 decodes monolithically (native behaviour)."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2TiledShapeDecode",
            category="3d",
            display_name="Trellis2 Tiled Shape Decode",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae"),
                IO.Int.Input("tile_size", default=48, min=0, max=256,
                             tooltip="Spatial tile size in latent cells. 0 decodes the whole latent at once; smaller values cap peak decoder VRAM on large shapes."),
                IO.Int.Input("tile_overlap", default=8, min=1, max=128,
                             tooltip="Latent cells of context shared between adjacent tiles. Higher values improve boundary fidelity at linear extra cost."),
            ],
            outputs=[
                IO.Mesh.Output("mesh"),
                ShapeSubdivides.Output(display_name="shape_subdivides"),
            ],
        )

    @classmethod
    def execute(cls, samples, vae, tile_size=24, tile_overlap=8):
        compat.install()
        # Mesh grid_size must match the coord resolution the upstream stage
        # ran at (1024 cascade -> 64, 1536 cascade -> 96).
        coord_resolution = samples.get("coord_resolution")
        if coord_resolution is not None:
            resolution = int(coord_resolution) * 16
        else:
            resolution = int(vae.first_stage_model.resolution.item())
        model_frame = samples.get("model_frame", "y_up")
        sample_tensor = samples["samples"]
        device = comfy.model_management.get_torch_device()
        coords = samples["coords"]
        vae.prepare_decode(sample_tensor.shape)
        trellis_vae = vae.first_stage_model
        coord_counts = samples.get("coord_counts")

        raw_samples = samples["samples"]
        mesh = []
        subs_per_sample = []
        if coord_counts is None:
            groups = [_flatten_one(raw_samples, coords)]
        else:
            groups = _split_samples(raw_samples, coords, coord_counts)

        for feats_i, coords_i in groups:
            coords_i = coords_i.to(device).clone()
            coords_i[:, 0] = 0
            feats_n = shape_slat_format.process_out(feats_i.to(device))
            if tile_size > 0:
                mesh_i, subs_i = decode_shape_slat_tiled(
                    trellis_vae.shape_dec, feats_n, coords_i, resolution,
                    vae.vae_dtype, int(tile_size), int(tile_overlap),
                )
            else:
                slat = SparseTensor(feats=feats_n, coords=coords_i)
                mesh_raw, subs_i = trellis_vae.decode_shape_slat(slat.to(vae.vae_dtype), resolution)
                mesh_i = [(v, f) for v, f in mesh_raw]
            mesh.append(mesh_i[0])
            subs_per_sample.append(subs_i)

        subs = []
        for stage_index in range(len(subs_per_sample[0])):
            stage_tensors = [sample_subs[stage_index] for sample_subs in subs_per_sample]
            feats_list = [stage_tensor.feats for stage_tensor in stage_tensors]
            coords_list = [stage_tensor.coords for stage_tensor in stage_tensors]
            subs.append(SparseTensor.from_tensor_list(feats_list, coords_list))

        # Rotate Z-up (Trellis2 training frame) vertices to glTF Y-up.
        if model_frame == "z_up":
            vert_list = [torch.stack([v[..., 0], v[..., 2], -v[..., 1]], dim=-1).float().cpu()
                         for v, _ in mesh]
        else:
            vert_list = [v.float().cpu() for v, _ in mesh]
        face_list = [f.int().cpu() for _, f in mesh]
        if all(v.shape == vert_list[0].shape for v in vert_list) and all(f.shape == face_list[0].shape for f in face_list):
            mesh_out = Types.MESH(vertices=torch.stack(vert_list), faces=torch.stack(face_list))
        else:
            mesh_out = pack_variable_mesh_batch(vert_list, face_list)
        return IO.NodeOutput(mesh_out, subs)


def _flatten_one(samples, coords):
    samples = samples.squeeze(-1).transpose(1, 2)
    return samples.reshape(-1, samples.shape[-1]), coords


def _split_samples(samples, coords, coord_counts):
    samples = samples.squeeze(-1).transpose(1, 2)   # [B, T, C]
    counts = [int(c) for c in coord_counts.tolist()]
    order = torch.argsort(coords[:, 0].to(torch.int64), stable=True)
    sorted_coords = coords.index_select(0, order)
    out = []
    start = 0
    for i, count in enumerate(counts):
        out.append((samples[i][:count], sorted_coords[start:start + count]))
        start += count
    return out


class Trellis2TiledTextureDecode(IO.ComfyNode):
    """Trellis2 texture SLAT -> voxel colors, guided by shape subdivisions.

    Drop-in replacement for VaeDecodeTextureTrellis; guides are matched by
    coordinate so subdivides produced by tiled shape decoding work directly.
    The color decoder itself also runs over spatial windows, bounding VRAM on
    dense shapes. tile_size=0 decodes monolithically (native behaviour)."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2TiledTextureDecode",
            category="3d",
            display_name="Trellis2 Tiled Texture Decode",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae"),
                ShapeSubdivides.Input("shape_subdivides"),
                IO.Int.Input("tile_size", default=48, min=0, max=256,
                             tooltip="Spatial tile size in latent cells. 0 decodes the whole latent at once; smaller values cap peak texture-decoder VRAM on dense shapes."),
                IO.Int.Input("tile_overlap", default=8, min=1, max=128,
                             tooltip="Latent cells of context shared between adjacent tiles."),
            ],
            outputs=[
                IO.Voxel.Output("voxel_colors"),
            ],
        )

    @classmethod
    def execute(cls, samples, vae, shape_subdivides, tile_size=48, tile_overlap=8):
        compat.install()
        sample_tensor = samples["samples"]
        device = comfy.model_management.get_torch_device()
        coords = samples["coords"]
        vae.prepare_decode(sample_tensor.shape)
        trellis_vae = vae.first_stage_model
        coord_counts = samples.get("coord_counts")
        model_frame = samples.get("model_frame", "y_up")
        coord_resolution = samples.get("coord_resolution")

        raw = samples["samples"]
        raw, coords = _flatten_batched_sparse_latent(raw, coords, coord_counts)
        raw = raw.to(device)
        feats = tex_slat_format.process_out(raw)
        coords = coords.to(device)

        if tile_size > 0:
            voxel = decode_tex_slat_tiled(
                trellis_vae.txt_dec, feats, coords, list(shape_subdivides),
                vae.vae_dtype, int(tile_size), int(tile_overlap),
            )
        else:
            slat = SparseTensor(feats=feats, coords=coords)
            voxel = trellis_vae.decode_tex_slat(slat.to(vae.vae_dtype), shape_subdivides)
        color_feats = voxel.feats
        voxel_coords = voxel.coords

        if coord_resolution is not None:
            tex_resolution = int(coord_resolution) * 16
        elif voxel_coords.numel() > 0 and voxel_coords.shape[-1] >= 3:
            spatial = voxel_coords[:, -3:] if voxel_coords.shape[-1] == 4 else voxel_coords
            max_idx = int(spatial.max().item()) + 1
            tex_resolution = next((r for r in (256, 512, 1024, 1536, 2048) if r >= max_idx), max_idx)
        else:
            tex_resolution = 1024

        # Remap Z-up voxel coords to Y-up: (x, y, z) -> (x, z, R-1-y), matching
        # the rotation applied to mesh vertices in the shape decode node.
        if model_frame == "z_up" and voxel_coords.numel() > 0 and voxel_coords.shape[-1] >= 3:
            R = tex_resolution
            if voxel_coords.shape[-1] == 4:
                batch_col = voxel_coords[:, :1]
                spatial = voxel_coords[:, 1:]
                spatial_yup = torch.stack(
                    [spatial[:, 0], spatial[:, 2], (R - 1) - spatial[:, 1]], dim=-1
                )
                voxel_coords = torch.cat([batch_col, spatial_yup], dim=-1)
            else:
                voxel_coords = torch.stack(
                    [voxel_coords[:, 0], voxel_coords[:, 2], (R - 1) - voxel_coords[:, 1]],
                    dim=-1,
                )

        voxel = Types.VOXEL(voxel_coords, color_feats, tex_resolution)
        return IO.NodeOutput(voxel)


class Trellis2TiledDecodeExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Trellis2TiledShapeDecode,
            Trellis2TiledTextureDecode,
        ]


async def comfy_entrypoint() -> Trellis2TiledDecodeExtension:
    compat.install()
    return Trellis2TiledDecodeExtension()
