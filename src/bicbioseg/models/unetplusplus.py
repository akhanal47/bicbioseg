"""UNet++ nested skip topology (Zhou et al., https://arxiv.org/abs/1807.10165).

An independent 2D implementation, with optional block ablations. No pretrained
weights or inference pruning; evaluation uses the deepest full-resolution head.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .unet import DoubleConv


class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels=3, n_classes=1, widths=(16, 32, 64, 128, 256),
                 normalization="batch", activation="relu", dropout=0.0,
                 residual=False, norm_groups=8, deep_supervision=False):
        super().__init__()
        from .options import normalize_model_options
        options = dict(widths=widths, normalization=normalization, activation=activation,
                       dropout=dropout, residual=residual, norm_groups=norm_groups,
                       deep_supervision=deep_supervision)
        normalize_model_options("unetplusplus", options, in_channels=in_channels,
                                num_classes=n_classes)
        self.in_channels = in_channels
        self.depth = len(widths) - 1
        self.deep_supervision = deep_supervision
        block = {k: v for k, v in options.items() if k not in ("widths", "deep_supervision")}
        self.nodes = nn.ModuleDict()
        for i, width in enumerate(widths):
            self.nodes[f"{i}_0"] = DoubleConv(in_channels if i == 0 else widths[i-1], width, **block)
        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                self.nodes[f"{i}_{j}"] = DoubleConv(j * widths[i] + widths[i+1], widths[i], **block)
        self.head = nn.Conv2d(widths[0], n_classes, 1)
        self.aux_heads = nn.ModuleList(nn.Conv2d(widths[0], n_classes, 1)
                                      for _ in range(self.depth - 1)) if deep_supervision else nn.ModuleList()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected NCHW input with {self.in_channels} channels.")
        if min(x.shape[-2:]) < 2**self.depth:
            raise ValueError("Input is too small for UNet++ depth.")
        nodes = {}
        for i in range(self.depth + 1):
            nodes[i, 0] = self.nodes[f"{i}_0"](x if i == 0 else F.max_pool2d(nodes[i-1, 0], 2))
        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                up = F.interpolate(nodes[i+1, j-1], size=nodes[i, 0].shape[-2:],
                                   mode="bilinear", align_corners=False)
                nodes[i, j] = self.nodes[f"{i}_{j}"](torch.cat([nodes[i, k] for k in range(j)] + [up], dim=1))
        logits = self.head(nodes[0, self.depth])
        if self.training and self.deep_supervision:
            return {"logits": logits, "aux_logits": [head(nodes[0, j])
                    for j, head in enumerate(self.aux_heads, 1)]}
        return logits
