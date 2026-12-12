"""Research controls must affect real models and survive experiment persistence."""
import pytest

torch = pytest.importorskip("torch")
from bicbioseg import Segmenter, SegmenterConfig, SegmentationExperiment
from bicbioseg.exceptions import ModelError


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


CASES = [
    ("segformer", dict(dims=(8, 16, 24, 32), heads=(1, 2, 3, 4), num_layers=1,
                      decoder_dim=8, dropout=.2, attention_dropout=.15, decoder_dropout=.1)),
    ("isnet", dict(base_channels=4, deep_supervision=True)),
    ("mednext_2d", dict(base_channels=4, block_counts=(1,)*9, expansion_ratios=(3,)*9,
                       deep_supervision=True)),
    ("unext_full", dict(widths=(4, 8, 16, 24, 32), shift_size=3, mlp_ratio=2,
                       deep_supervision=True)),
    ("deit", dict(decoder_channels=(16, 8, 4, 4), drop_path_rate=.2)),
    ("dinov3_seg", dict(decoder_channels=(16, 8, 4, 4), feature_indices=(0, 11), drop_path_rate=.2)),
    ("pvtformer_full", dict(variant="b0", decoder_channels=4, drop_path_rate=.2, deep_supervision=True)),
    ("efficientvit_seg", dict(decoder_channels=4, decoder_depth=1, head_expansion=2)),
]


@pytest.mark.parametrize("architecture,options", CASES)
def test_controls_backward_and_reload(architecture, options, tmp_path):
    if architecture in {"deit", "dinov3_seg", "pvtformer_full", "efficientvit_seg"}:
        pytest.importorskip("timm")
    segmenter = Segmenter(architecture, num_classes=3, image_size=(33, 41), device="cpu", **options)
    x = torch.randn(2, 3, 33, 41)
    main, auxiliary = segmenter._forward_predictions(x)
    assert main.shape == (2, 3, 33, 41)
    (main.square().mean() + sum(t.square().mean() for t in auxiliary)).backward()
    grads = [p.grad for p in segmenter.model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    segmenter.model.eval()
    with torch.no_grad():
        expected = segmenter.model(x)
    segmenter.save(tmp_path / "model.pt")
    restored = Segmenter.load(tmp_path / "model.pt", device="cpu")
    assert restored.model_kwargs == segmenter.model_kwargs
    restored.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(expected, restored.model(x))
    config = SegmenterConfig(architecture=architecture, model_kwargs=options)
    config.save(tmp_path / "config.json")
    assert SegmenterConfig.load(tmp_path / "config.json") == config


@pytest.mark.parametrize("architecture,options", [
    ("isnet", {"base_channels": 3}), ("mednext_2d", {"expansion_ratios": [2]*8}),
    ("unext_full", {"shift_size": 2}), ("unext_full", {"mlp_ratio": False}),
    ("dinov3_seg", {"feature_indices": [11, 0]}),
    ("dinov3_seg", {"feature_indices": [0, 0]}),
    ("dinov3_seg", {"feature_indices": [12]}),
    ("dinov3_seg", {"feature_indices": []}),
    ("segformer", {"attention_dropout": float("nan")}),
    ("deit", {"drop_path_rate": 1}), ("efficientvit_seg", {"head_expansion": 0}),
])
def test_invalid_controls(architecture, options):
    with pytest.raises(ModelError):
        SegmenterConfig(architecture=architecture, model_kwargs=options)


def test_direct_keywords_and_experiment(tmp_path):
    with pytest.raises(ModelError, match="supplied twice"):
        Segmenter("mednext_2d", model_kwargs={"base_channels": 4}, base_channels=4)
    with pytest.raises(ModelError, match="Unsupported"):
        Segmenter("mednext_2d", base_channnels=4)
    experiment = SegmentationExperiment([], [], model="mednext_2d", work_dir=tmp_path,
                                         device="cpu", base_channels=4, expansion_ratios=[2]*9)
    assert experiment.experiment_config.model_kwargs == experiment.segmenter.model_kwargs
    path = tmp_path / "experiment.json"
    experiment.save_config(path)
    restored = SegmentationExperiment.from_config(path)
    assert restored.segmenter.model_kwargs == experiment.segmenter.model_kwargs


def test_controls_change_architecture_and_regularization():
    from bicbioseg.models.unext_full import ShiftedMLP
    from bicbioseg.models.mednext_2d import MedNeXt2D
    from bicbioseg.models.segformer import Segformer
    assert ShiftedMLP(8, mlp_ratio=3).first.out_channels == 24
    assert MedNeXt2D(base_channels=4, expansion_ratios=(3,)*9).encoder[0][0].expand.out_channels == 12
    model = Segformer(dropout=.2, attention_dropout=.3, decoder_dropout=.4)
    assert model.mit.stages[0][2][0][0].fn.attention_dropout.p == .3
    assert model.mit.stages[0][2][0][1].fn.dropout.p == .2
    assert model.decoder_dropout.p == .4
