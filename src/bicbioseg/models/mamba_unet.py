"""
2D Mamba-UNet with a portable PyTorch selective scan.
Architecture based on Wang et al. (https://arxiv.org/abs/2402.05079).
The original preset follows https://github.com/ziyangwang007/Mamba-UNet.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..exceptions import ModelError
from ._common import PatchExpand
from .options import MAMBA_PRESETS, normalize_model_options


def _prefix_scan(decay, update):
    # h[t] = decay[t] * h[t-1] + update[t] along dim 1, starting at zero.
    length = update.size(1)
    if length == 1:
        # evaluate the zero initial state explicitly so even a 1x1 bottleneck, gives the decay parameters a zero gradient instead of leaving them unused.
        return decay * 0 + update

    # compose adjacent affine maps. Recursion gives states at indices 1, 3,... in log depth without dividing by potentially tiny decay products.
    left, right = slice(0, length - 1, 2), slice(1, length, 2)
    odd = _prefix_scan(
        decay[:, right] * decay[:, left],
        decay[:, right] * update[:, left] + update[:, right],
    )
    # Fill indices 2, 4, ... from the preceding odd states and interleave.
    rest = update[:, 2::2] + decay[:, 2::2] * odd[:, :(length - 1) // 2]
    even = torch.cat((update[:, :1], rest), dim=1)
    pairs = torch.stack((even[:, :length // 2], odd), dim=2).flatten(1, 2)
    return torch.cat((pairs, even[:, -1:]), dim=1) if length % 2 else pairs


class _SelectiveScan(nn.Module):
    # one direction, with input-dependent time steps, write and read vectors.

    def __init__(self, channels, d_state, rank):
        super().__init__()
        self.d_state = d_state
        self.rank = rank
        self.project = nn.Linear(channels, rank + 2 * d_state, bias=False)
        self.step = nn.Linear(rank, channels)
        self.log_rates = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(channels, 1))
        self.skip = nn.Parameter(torch.ones(channels))
        # Initialize the time steps log-uniformly between 0.001 and 0.1.
        with torch.no_grad():
            dt = torch.empty_like(self.step.bias).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.step.bias.copy_(torch.expm1(dt).log())

    def forward(self, x):
        dt, write, read = self.project(x).split((self.rank, self.d_state, self.d_state), dim=-1)
        dt = self.step(dt)
        # Keep the recurrent state at least float32 under mixed precision.
        dtype = torch.promote_types(x.dtype, torch.float32)
        step = F.softplus(dt.to(dtype))
        decay = torch.exp(-step.unsqueeze(-1) * self.log_rates.to(dtype).exp())
        update = (step * x).unsqueeze(-1) * write.unsqueeze(-2)
        states = _prefix_scan(decay, update)
        y = (states * read.unsqueeze(-2)).sum(dim=-1) + self.skip * x
        return y.to(x.dtype)


def _cuda_scan():
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as exc:
        raise ModelError("Install a CUDA-compatible mamba-ssm build or use scan_backend='torch'.") from exc
    return selective_scan_fn


def _fused_cross_scan(grid, scans, scan_fn):
    # run all directions in one call
    b, h, w, c = grid.shape
    rows = grid.flatten(1, 2)
    cols = grid.transpose(1, 2).flatten(1, 2)
    sequences = (rows, rows.flip(1), cols, cols.flip(1))
    steps, writes, reads = [], [], []
    for scan, sequence in zip(scans, sequences):
        dt, write, read = scan.project(sequence).split((scan.rank, scan.d_state, scan.d_state), dim=-1)
        steps.append(F.linear(dt, scan.step.weight))
        writes.append(write)
        reads.append(read)

    def pack(parts):
        return torch.stack(tuple(parts), dim=1).transpose(2, 3).contiguous().float()

    result = scan_fn(
        pack(sequences).flatten(1, 2), pack(steps).flatten(1, 2),
        -torch.cat([s.log_rates for s in scans]).float().exp(),
        pack(writes), pack(reads), torch.cat([s.skip for s in scans]).float(),
        delta_bias=torch.cat([s.step.bias for s in scans]).float(), delta_softplus=True,
    )
    forward, reverse, down, up = result.reshape(b, 4, c, h * w).transpose(2, 3).unbind(1)
    return ((forward + reverse.flip(1)).reshape(b, h, w, c)
            + (down + up.flip(1)).reshape(b, w, h, c).transpose(1, 2))


class _VSSBlock(nn.Module):
    # visual state-space block
    def __init__(self, width, d_state, expand, drop_path=0.0, scan_backend="torch"):
        super().__init__()
        self.drop_path = drop_path
        self.scan_backend = scan_backend
        inner = width * expand
        self.norm = nn.LayerNorm(width)
        self.project = nn.Linear(width, 2 * inner, bias=False)
        self.local = nn.Conv2d(inner, inner, 3, padding=1, groups=inner)
        self.scans = nn.ModuleList(
            _SelectiveScan(inner, d_state, math.ceil(width / 16)) for _ in range(4)
        )
        self.out_norm = nn.LayerNorm(inner)
        self.out = nn.Linear(inner, width, bias=False)

    def _cross_scan(self, grid):
        if self.scan_backend == "mamba_ssm":
            if not grid.is_cuda:
                raise ModelError("scan_backend='mamba_ssm' requires CUDA. Use 'torch' for CPU or MPS.")
            return _fused_cross_scan(grid, self.scans, _cuda_scan())
        # Row-major and column-major traversals, each forward and backward.
        merged = 0
        for index, scan in enumerate(self.scans):
            transposed, reverse = index >= 2, index % 2
            view = grid.transpose(1, 2) if transposed else grid
            seq = view.flatten(1, 2)
            if reverse:
                seq = seq.flip(1)
            # Recompute one direction at a time instead of saving every state
            # at every resolution until backward.
            if self.training and torch.is_grad_enabled():
                y = checkpoint(scan, seq, use_reentrant=False, preserve_rng_state=False)
            else:
                y = scan(seq)
            if reverse:
                y = y.flip(1)
            y = y.reshape_as(view)
            merged = merged + (y.transpose(1, 2) if transposed else y)
        return merged

    def forward(self, x):
        features, gate = self.project(self.norm(x)).chunk(2, dim=-1)
        features = self.local(features.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        mixed = self._cross_scan(F.silu(features))
        residual = self.out(self.out_norm(mixed).to(gate.dtype) * F.silu(gate))
        if self.training and self.drop_path:
            keep = 1.0 - self.drop_path
            mask = residual.new_empty((len(x), 1, 1, 1)).bernoulli_(keep)
            residual = residual * (mask / keep)
        return x + residual


class _PatchMerge(nn.Module):
    def __init__(self, width, column_first=False):
        super().__init__()
        self.column_first = column_first
        self.norm = nn.LayerNorm(4 * width)
        self.reduce = nn.Linear(4 * width, 2 * width, bias=False)

    def forward(self, x):
        b, h, w, c = x.shape
        patches = x.reshape(b, h // 2, 2, w // 2, 2, c).transpose(2, 3)
        if self.column_first:
            patches = patches.transpose(3, 4)
        return self.reduce(self.norm(patches.flatten(3)))


class MambaUNet(nn.Module):
    # four stages with skip fusion

    def __init__(self, in_channels=3, n_classes=1, base_channels=None, depths=(2, 2, 2, 2),
                 d_state=None, expand=2, deep_supervision=False, variant="lite",
                 drop_path_rate=None, scan_backend="torch"):
        super().__init__()
        normalize_model_options(
            "mamba_unet", dict(base_channels=base_channels, depths=depths, d_state=d_state,
                               expand=expand, deep_supervision=deep_supervision, variant=variant,
                               drop_path_rate=drop_path_rate, scan_backend=scan_backend),
            in_channels=in_channels, num_classes=n_classes,
        )
        self.variant = variant
        self.in_channels = in_channels
        self.deep_supervision = deep_supervision
        default_width, default_state, default_rate = MAMBA_PRESETS[variant]
        base_channels = default_width if base_channels is None else base_channels
        d_state = default_state if d_state is None else d_state
        drop_path_rate = default_rate if drop_path_rate is None else drop_path_rate
        reference = variant != "lite"
        widths = [base_channels * 2**i for i in range(4)]
        total = sum(depths)

        def stage(i):
            offset = sum(depths[:i])
            return nn.Sequential(*(
                _VSSBlock(widths[i], d_state, expand, drop_path_rate * (offset + j) / (total - 1), scan_backend)
                for j in range(depths[i])
            ))

        embed_channels = 3 if reference and in_channels == 1 else in_channels
        self.embed = nn.Conv2d(embed_channels, base_channels, kernel_size=4, stride=4)
        self.embed_norm = nn.LayerNorm(base_channels)
        self.encoder = nn.ModuleList(stage(i) for i in range(3))
        self.merges = nn.ModuleList(_PatchMerge(w, column_first=reference) for w in widths[:-1])
        self.bottleneck = stage(3)
        self.bottleneck_norm = nn.LayerNorm(widths[-1]) if reference else nn.Identity()
        self.expansions = nn.ModuleList(PatchExpand(2 * w, w) for w in reversed(widths[:-1]))
        self.fusions = nn.ModuleList(nn.Linear(2 * w, w) for w in reversed(widths[:-1]))
        self.decoder = nn.ModuleList(stage(i) for i in (2, 1, 0))
        self.aux_heads = nn.ModuleList(
            nn.Linear(w, n_classes) for w in (widths[2], widths[1])
        ) if deep_supervision else nn.ModuleList()
        self.decoder_norm = nn.LayerNorm(base_channels) if reference else nn.Identity()
        self.final_expand = PatchExpand(base_channels, base_channels, scale=4)
        self.head = (nn.Conv2d(base_channels, n_classes, 1, bias=False) if reference
                     else nn.Linear(base_channels, n_classes))
        if reference:
            self._init_reference_weights()

    def _init_reference_weights(self):
        # Upstream stores the selective projections as packed parameters outside the Linear initializer.
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Linear) and ".scans." not in name:
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def load_upstream_weights(self, checkpoint):
        # get VMamba-Tiny encoder or the authors' full Mamba-UNet
        from ._mamba_weights import load_upstream_weights
        return load_upstream_weights(self, checkpoint)

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != self.in_channels or min(x.shape[-2:]) < 1:
            raise ValueError(f"Expected NCHW input with {self.in_channels} channels and positive spatial dimensions.")
        height, width = x.shape[-2:]
        x = F.pad(x, (0, -width % 32, 0, -height % 32))
        padded_size = x.shape[-2:]
        if self.embed.in_channels != self.in_channels:
            x = x.expand(-1, 3, -1, -1)
        x = self.embed_norm(self.embed(x).permute(0, 2, 3, 1))
        skips = []
        for blocks, merge in zip(self.encoder, self.merges):
            encoded = blocks(x)
            skips.append(encoded if self.variant == "lite" else x)
            x = merge(encoded)
        x = self.bottleneck_norm(self.bottleneck(x))
        auxiliary = []
        for i, (expand, fuse, blocks) in enumerate(zip(self.expansions, self.fusions, self.decoder)):
            x = blocks(fuse(torch.cat((expand(x), skips.pop()), dim=-1)))
            if self.training and i < len(self.aux_heads):
                aux = self.aux_heads[i](x).permute(0, 3, 1, 2)
                aux = F.interpolate(aux, size=padded_size, mode="bilinear", align_corners=False)
                auxiliary.append(aux[..., :height, :width])
        x = self.final_expand(self.decoder_norm(x))
        logits = self.head(x).permute(0, 3, 1, 2) if self.variant == "lite" else self.head(x.permute(0, 3, 1, 2))
        logits = logits[..., :height, :width]
        return {"logits": logits, "aux_logits": auxiliary} if auxiliary else logits
