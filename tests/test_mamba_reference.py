"""Compare scan layouts on CPU and optionally check against the authors' mamba_sys.py."""

import os
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from bicbioseg.models import MambaUNet
from bicbioseg.models.mamba_unet import _VSSBlock, _fused_cross_scan


def _sequential_scan(u, delta, A, B, C, D, *, delta_bias, delta_softplus, z=None, return_last_state=False):
    """Independent CPU recurrence for the grouped selective_scan_fn interface."""
    assert delta_softplus and z is None and not return_last_state
    batch, channels, length = u.shape
    groups = B.size(1)
    step = F.softplus(delta + delta_bias[:, None])
    state = u.new_zeros(batch, channels, A.size(1))
    outputs = []
    for i in range(length):
        write = B[..., i].repeat_interleave(channels // groups, dim=1)
        read = C[..., i].repeat_interleave(channels // groups, dim=1)
        dt = step[..., i, None]
        state = (dt * A).exp() * state + dt * u[..., i, None] * write
        outputs.append((state * read).sum(-1) + D * u[..., i])
    return torch.stack(outputs, dim=-1)


def test_grouped_scan_layout_and_gradients():
    block = _VSSBlock(8, 3, 2).eval()
    x = torch.randn(2, 3, 5, 16, requires_grad=True)
    expected = block._cross_scan(x)
    actual = _fused_cross_scan(x, block.scans, _sequential_scan)
    torch.testing.assert_close(actual, expected)
    inputs = (x, *block.scans.parameters())
    grad = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_kernel_matches_portable_scan():
    pytest.importorskip("mamba_ssm")
    block = _VSSBlock(16, 8, 2).cuda().eval()
    x = torch.randn(2, 4, 7, 32, device="cuda", requires_grad=True)
    expected = block._cross_scan(x)
    block.scan_backend = "mamba_ssm"
    actual = block._cross_scan(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    inputs = (x, *block.scans.parameters())
    for a, b in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
        torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-4)


@pytest.mark.skipif(not os.getenv("MAMBA_UNET_REFERENCE"), reason="upstream Mamba-UNet checkout not supplied")
def test_original_matches_upstream_with_shared_weights(monkeypatch):
    root = Path(os.environ["MAMBA_UNET_REFERENCE"])
    monkeypatch.syspath_prepend(str(root / "code" / "networks"))
    import mamba_sys

    monkeypatch.setattr(mamba_sys, "selective_scan_fn", _sequential_scan, raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        _compare_upstream(mamba_sys)


def _compare_upstream(mamba_sys):
    reference = mamba_sys.VSSM(in_chans=3, num_classes=3, depths=[2] * 4, drop_path_rate=0.2).eval()
    x = torch.rand(1, 1, 64, 96)
    local = MambaUNet(variant="original", in_channels=1, n_classes=3).eval()
    weights = {"mamba_unet." + k: v for k, v in reference.state_dict().items()}
    report = local.load_upstream_weights(weights)
    assert not report.missing_keys
    with torch.no_grad():
        expected = reference(x.repeat(1, 3, 1, 1))
        torch.testing.assert_close(local(x), expected, atol=2e-5, rtol=1e-4)

    if path := os.getenv("VMAMBA_TINY_CHECKPOINT"):
        encoder = torch.load(path, map_location="cpu", weights_only=True)["model"]
        local.load_upstream_weights(encoder)
        # Mirror the classification weights using the authors' wrapper convention.
        mirrored = dict(encoder)
        for key, value in encoder.items():
            if key.startswith("layers."):
                _, index, suffix = key.split(".", 2)
                mirrored[f"layers_up.{3 - int(index)}.{suffix}"] = value
        reference.load_state_dict(mirrored, strict=False)
        with torch.no_grad():
            expected = reference(x.repeat(1, 3, 1, 1))
            torch.testing.assert_close(local(x), expected, atol=3e-5, rtol=1e-4)
