import pytest
import torch
from torch.nn import functional as F

from bicbioseg import Segmenter, SegmenterConfig
from bicbioseg.exceptions import ModelError
from bicbioseg.models import MambaUNet
from bicbioseg.models.mamba_unet import _SelectiveScan, _VSSBlock


SMALL = dict(base_channels=4, depths=(1, 1, 1, 1), d_state=3, expand=1)


def test_segmenter_mamba_unet():
    model = Segmenter(
        architecture="mamba_unet",
        image_size=(256, 256),
        in_channels=1,
        num_classes=3,
        model_kwargs={"base_channels": 32, "d_state": 8},
        device="cpu",
    )
    assert isinstance(model.model, MambaUNet)
    assert model.validate_setup()["output_shape"] == (1, 3, 256, 256)
    metadata = Segmenter.available_models(detailed=True)["mamba_unet"]
    assert metadata["dependencies"] == ["torch"]
    assert metadata["presets"] == ["lite", "small", "original"]
    assert metadata["preset_argument"] == "variant"
    assert metadata["deep_supervision"] is True


@pytest.mark.parametrize("length", [1, 7, 16])
def test_selective_scan_matches_sequential_recurrence_and_gradients(length):
    scan = _SelectiveScan(channels=4, d_state=3, rank=2).double()
    x = torch.randn(2, length, 4, dtype=torch.double, requires_grad=True)
    actual = scan(x)
    state = x.new_zeros(2, 4, 3)
    outputs = []
    for token in x.unbind(1):
        dt, write, read = scan.project(token).split((2, 3, 3), dim=-1)
        step = F.softplus(scan.step(dt)).unsqueeze(-1)
        state = torch.exp(-step * scan.log_rates.exp()) * state
        state = state + step * token.unsqueeze(-1) * write.unsqueeze(1)
        outputs.append((state * read.unsqueeze(1)).sum(-1) + scan.skip * token)
    expected = torch.stack(outputs, dim=1)
    torch.testing.assert_close(actual, expected)
    inputs = (x, *scan.parameters())
    actual_grads = torch.autograd.grad(actual.sum(), inputs)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b)


def test_cross_scan_restores_each_direction_to_the_same_pixels():
    block = _VSSBlock(4, d_state=2, expand=1).eval()
    grid = torch.randn(2, 3, 5, 4)
    # Explicit pixel coordinates check scan order independently of reshape/flip.
    rows = [(r, c) for r in range(3) for c in range(5)]
    cols = [(r, c) for c in range(5) for r in range(3)]
    expected = torch.zeros_like(grid)
    with torch.no_grad():
        for scan, order in zip(block.scans, (rows, rows[::-1], cols, cols[::-1])):
            seq = torch.stack([grid[:, r, c] for r, c in order], dim=1)
            for (r, c), value in zip(order, scan(seq).unbind(1)):
                expected[:, r, c] += value
        torch.testing.assert_close(block._cross_scan(grid), expected)


def test_gradients_reach_all_four_directions():
    segmenter = Segmenter(
        architecture="mamba-unet", in_channels=2, num_classes=3, image_size=(35, 67),
        model_kwargs={**SMALL, "deep_supervision": True}, device="cpu",
    )
    assert segmenter.architecture == "mamba_unet"
    model = segmenter.model
    images = torch.randn(2, 2, 35, 67)
    result = model(images)
    assert len(result["aux_logits"]) == 2
    predictions = [result["logits"], *result["aux_logits"]]
    assert all(y.shape == (2, 3, 35, 67) for y in predictions)
    targets = torch.randint(3, (2, 35, 67))
    sum(F.cross_entropy(y, targets) for y in predictions).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for scan in model.encoder[0][0].scans:
        assert scan.log_rates.grad.abs().sum() > 0


def test_binary_output_and_input_validation():
    model = MambaUNet(in_channels=1, **SMALL)
    logits = model(torch.rand(1, 1, 13, 21))
    assert logits.shape == (1, 1, 13, 21)
    logits.mean().backward()
    for scan in model.bottleneck[0].scans:
        torch.testing.assert_close(scan.log_rates.grad, torch.zeros_like(scan.log_rates))
    with pytest.raises(ValueError, match="NCHW"):
        model(torch.rand(1, 3, 32, 32))


@pytest.mark.parametrize("key,value", [
    ("depths", [1, 2]), ("depths", [1, 0, 1, 1]), ("base_channels", 1),
    ("d_state", 0), ("expand", True), ("deep_supervision", 1),
    ("variant", "large"), ("drop_path_rate", -0.1), ("drop_path_rate", 1), ("scan_backend", "invalid"),
])
def test_invalid_options_fail_before_construction(key, value):
    with pytest.raises(ModelError, match=key):
        SegmenterConfig(architecture="mambaunet", model_kwargs={key: value})
    with pytest.raises(ModelError, match=key):
        MambaUNet(**{key: value})


@pytest.mark.parametrize("variant,width,state,count", [
    ("lite", 32, 8, 2_255_779),
    ("small", 64, 16, 8_901_568),
    ("original", 96, 16, 19_121_568),
])
def test_variant_defaults(variant, width, state, count):
    model = Segmenter("mamba_unet", variant=variant, in_channels=1, num_classes=3, device="cpu").model
    assert model.embed.out_channels == width
    assert model.embed.in_channels == (1 if variant == "lite" else 3)
    assert model.encoder[0][0].scans[0].d_state == state
    assert sum(p.numel() for p in model.parameters()) == count
    assert sum(isinstance(m, _VSSBlock) for m in model.modules()) == 14
    assert model.bottleneck[-1].drop_path == pytest.approx(0 if variant == "lite" else 0.2)
    if variant != "lite":
        assert isinstance(model.bottleneck_norm, torch.nn.LayerNorm)
        assert isinstance(model.decoder_norm, torch.nn.LayerNorm)
        assert model.head.bias is None
        assert model.fusions[0].bias.count_nonzero() == 0
        assert model.encoder[0][0].scans[0].step.bias.max() < 0
    with torch.no_grad():
        assert model.eval()(torch.rand(1, 1, 31, 47)).shape == (1, 3, 31, 47)


@pytest.mark.parametrize("variant", ["lite", "small", "original"])
def test_variant_skips_and_restore(variant, tmp_path):
    segmenter = Segmenter("mamba_unet", variant=variant, in_channels=1, num_classes=3, device="cpu",
                          deep_supervision=True, drop_path_rate=0, **SMALL)
    model = segmenter.model
    images = torch.rand(1, 1, 35, 51)
    result = model(images)
    assert len(result["aux_logits"]) == 2
    sum(t.square().mean() for t in [result["logits"], *result["aux_logits"]]).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    features = {}

    def capture_stage(module, inputs, output):
        features["skip"] = output if variant == "lite" else inputs[0]

    def capture_fusion(module, inputs):
        features["fused"] = inputs[0].chunk(2, dim=-1)[1]

    model.encoder[0].register_forward_hook(capture_stage)
    model.fusions[-1].register_forward_pre_hook(capture_fusion)
    with torch.no_grad():
        logits = model(images)
        torch.testing.assert_close(features["skip"], features["fused"])
        restored = Segmenter.load(segmenter.save(tmp_path / "model.pt"), device="cpu")
        assert restored.model.variant == variant
        torch.testing.assert_close(restored.model(images), logits)


def test_drop_path_schedule_and_training_only_mask():
    model = MambaUNet(variant="original", drop_path_rate=0.6, **SMALL)
    assert [s[0].drop_path for s in model.encoder] == pytest.approx([0, 0.2, 0.4])
    assert [s[0].drop_path for s in model.decoder] == pytest.approx([0.4, 0.2, 0])
    block = model.bottleneck[0]
    x = torch.randn(32, 1, 2, 32)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected = block.eval()(x)
        torch.testing.assert_close(block(x), expected)
        actual = block.train()(x)
        dropped = (actual == x).flatten(1).all(dim=1)
        assert dropped.any() and not dropped.all()
        torch.testing.assert_close(actual[~dropped], (x + (expected - x) / 0.4)[~dropped])


def test_explicit_cuda_backend_on_cpu():
    model = MambaUNet(scan_backend="mamba_ssm", **SMALL)
    with pytest.raises(ModelError, match="requires CUDA"):
        model(torch.zeros(1, 3, 32, 32))


def _tiny_vmamba_state():
    # Build an encoder-only checkpoint with the upstream layout and distinct direction weights.
    state = {}

    def linear(key, out_dim, in_dim=None, bias=True):
        state[key + ".weight"] = torch.randn(out_dim, in_dim) if in_dim else torch.randn(out_dim)
        if bias:
            state[key + ".bias"] = torch.randn(out_dim)

    state["patch_embed.proj.weight"] = torch.randn(4, 3, 4, 4)
    state["patch_embed.proj.bias"] = torch.randn(4)
    linear("patch_embed.norm", 4)
    linear("norm", 32)
    for i, width in enumerate((4, 8, 16, 32)):
        prefix = f"layers.{i}"
        if i < 3:
            linear(prefix + ".downsample.norm", 4 * width)
            linear(prefix + ".downsample.reduction", 2 * width, 4 * width, False)
        linear(prefix + ".blocks.0.ln_1", width)
        attn = prefix + ".blocks.0.self_attention."
        linear(attn + "in_proj", 2 * width, width, False)
        linear(attn + "out_proj", width, width, False)
        linear(attn + "out_norm", width)
        rank = (width + 15) // 16
        state[attn + "conv2d.weight"] = torch.randn(width, 1, 3, 3)
        state[attn + "conv2d.bias"] = torch.randn(width)
        state[attn + "x_proj_weight"] = torch.randn(4, rank + 6, width)
        state[attn + "dt_projs_weight"] = torch.randn(4, width, rank)
        state[attn + "dt_projs_bias"] = torch.randn(4, width)
        state[attn + "A_logs"] = torch.randn(4 * width, 3)
        state[attn + "Ds"] = torch.randn(4 * width)
    return state


def test_vmamba_encoder_import_and_validation(tmp_path):
    state = _tiny_vmamba_state()
    path = tmp_path / "tiny.pth"
    torch.save({"model": state}, path)
    segmenter = Segmenter("mamba_unet", variant="original", device="cpu", **SMALL)
    model = segmenter.model
    head = model.head.weight.detach().clone()
    segmenter.load_weights(path)
    torch.testing.assert_close(model.head.weight, head)
    torch.testing.assert_close(model.embed.weight, state["patch_embed.proj.weight"])
    torch.testing.assert_close(model.merges[1].reduce.weight, state["layers.1.downsample.reduction.weight"])
    for stage, decoder in zip(model.encoder, reversed(model.decoder)):
        for local, mirrored in zip(stage.parameters(), decoder.parameters()):
            torch.testing.assert_close(local, mirrored)
            assert local.data_ptr() != mirrored.data_ptr()
    for idx, upstream in enumerate((0, 2, 1, 3)):
        scan = model.encoder[0][0].scans[idx]
        prefix = "layers.0.blocks.0.self_attention."
        torch.testing.assert_close(scan.log_rates, state[prefix + "A_logs"].view(4, 4, 3)[upstream])
        torch.testing.assert_close(scan.project.weight, state[prefix + "x_proj_weight"][upstream])
    before = model.embed.weight.detach().clone()
    state["patch_embed.proj.weight"].zero_()
    state["norm.weight"] = torch.rand(1)
    with pytest.raises(ModelError, match="norm.weight"):
        model.load_upstream_weights(state)
    torch.testing.assert_close(model.embed.weight, before)
    with pytest.raises(ModelError, match="original"):
        MambaUNet(**SMALL).load_upstream_weights(state)
