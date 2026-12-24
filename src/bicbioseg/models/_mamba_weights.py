"""Convert the original VMamba-Tiny and Mamba-UNet parameter layouts."""

from collections.abc import Mapping

import torch

from ..exceptions import ModelError


def load_upstream_weights(model, checkpoint):
    # validate the complete mapping before copying any tensors
    if model.variant != "original":
        raise ModelError("Upstream Mamba-UNet weights require variant='original'.")
    source = checkpoint
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(source.get(key), Mapping):
            source = source[key]
            break
    source = {k.removeprefix("module.").removeprefix("mamba_unet."): v for k, v in source.items()}
    full = any(k.startswith(("layers_up.", "output.", "concat_back_dim.", "up.", "norm_up.")) for k in source)
    target = model.state_dict()
    converted = {}

    def tensor(key, shape):
        value = source.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != shape:
            raise ModelError(f"Missing or incompatible upstream tensor '{key}'. Expected shape {tuple(shape)}.")
        return value

    def module(dst, src):
        for suffix in ("weight", "bias"):
            key = f"{dst}.{suffix}"
            if key in target:
                converted[key] = tensor(f"{src}.{suffix}", target[key].shape)

    def stage(dst, src, blocks):
        for i in range(len(blocks)):
            local = f"{dst}.{i}"
            upstream = f"{src}.blocks.{i}"
            module(f"{local}.norm", f"{upstream}.ln_1")
            attention = f"{upstream}.self_attention"
            for name, original in (("project", "in_proj"), ("local", "conv2d"),
                                   ("out_norm", "out_norm"), ("out", "out_proj")):
                module(f"{local}.{name}", f"{attention}.{original}")

            # upstream packs rows, columns, reversed rows, reversed columns.
            for name, original in (("project.weight", "x_proj_weight"), ("step.weight", "dt_projs_weight"),
                                   ("step.bias", "dt_projs_bias"), ("log_rates", "A_logs"), ("skip", "Ds")):
                shape = target[f"{local}.scans.0.{name}"].shape
                packed = (4 * shape[0], *shape[1:]) if original in ("A_logs", "Ds") else (4, *shape)
                values = tensor(f"{attention}.{original}", packed).reshape(4, *shape)
                for index, direction in enumerate((0, 2, 1, 3)):
                    converted[f"{local}.scans.{index}.{name}"] = values[direction]

    module("embed", "patch_embed.proj")
    module("embed_norm", "patch_embed.norm")

    for i, blocks in enumerate(model.encoder):
        stage(f"encoder.{i}", f"layers.{i}", blocks)
        module(f"merges.{i}.norm", f"layers.{i}.downsample.norm")
        module(f"merges.{i}.reduce", f"layers.{i}.downsample.reduction")
    stage("bottleneck", "layers.3", model.bottleneck)
    module("bottleneck_norm", "norm")

    for i, blocks in enumerate(model.decoder):
        # classification checkpoint initializes mirrored decoder blocks from the encoder.
        src = f"layers_up.{i + 1}" if full else f"layers.{2 - i}"
        stage(f"decoder.{i}", src, blocks)
        if full:
            module(f"fusions.{i}", f"concat_back_dim.{i + 1}")
            expand = "layers_up.0" if i == 0 else f"layers_up.{i}.upsample"
            module(f"expansions.{i}.projection", f"{expand}.expand")
            module(f"expansions.{i}.norm", f"{expand}.norm")
    if full:
        module("decoder_norm", "norm_up")
        module("final_expand.projection", "up.expand")
        module("final_expand.norm", "up.norm")
        module("head", "output")
        
    return model.load_state_dict(converted, strict=False)
