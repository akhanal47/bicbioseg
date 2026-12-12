import pytest

torch = pytest.importorskip("torch")
from bicbioseg import Segmenter, SegmenterConfig, TrainingConfig
from bicbioseg.exceptions import ModelError


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def make_model(architecture, **kwargs):
    options = {"widths": [4, 8, 16]} if architecture == "unetplusplus" else {
        "base_channels": 4, "num_decoder_blocks": 2}
    return Segmenter(architecture=architecture, in_channels=2, num_classes=3,
                     image_size=(17, 23), device="cpu", model_kwargs={**options, **kwargs})


@pytest.mark.parametrize("architecture", ["unet", "cattention_unet", "unetplusplus"])
@pytest.mark.parametrize("normalization", ["batch", "group", "instance", "none"])
def test_research_blocks_backward_and_roundtrip(architecture, normalization, tmp_path):
    segmenter = make_model(architecture, normalization=normalization, activation="silu",
                           dropout=.15, residual=True, deep_supervision=True)
    images = torch.randn(2, 2, 17, 23)
    main, aux = segmenter._forward_predictions(images)
    assert main.shape == (2, 3, 17, 23) and len(aux) == 1
    (main.square().mean() + sum(a.square().mean() for a in aux)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in segmenter.model.parameters())
    segmenter.model.eval()
    expected = segmenter.model(images)
    path = tmp_path / "model.pt"
    segmenter.save(path)
    restored = Segmenter.load(path, device="cpu")
    restored.model.eval()
    torch.testing.assert_close(expected, restored.model(images))


@pytest.mark.parametrize("bilinear", [True, False])
def test_unet_depth_and_aux_order(bilinear):
    model = Segmenter(image_size=(33, 41), device="cpu", model_kwargs={
        "base_channels": 4, "num_decoder_blocks": 3, "bilinear": bilinear,
        "normalization": "group", "deep_supervision": True})
    out = model.model(torch.rand(1, 3, 33, 41))
    assert [x.shape[-2:] for x in out["aux_logits"]] == [(8, 10), (16, 20)]


def test_option_validation_and_json(tmp_path):
    config = SegmenterConfig(architecture="unet++", model_kwargs={"widths": [4, 8, 16]})
    config.save(tmp_path / "config.json")
    assert SegmenterConfig.load(tmp_path / "config.json") == config
    for kwargs in ({"widths": [4]}, {"widths": [4]*7}, {"dropout": 1},
                   {"normalization": "invalid"}, {"norm_groups": 0}):
        with pytest.raises(ModelError):
            SegmenterConfig(architecture="unetplusplus", model_kwargs=kwargs)


def test_optimizer_configuration_resume(tmp_path):
    torch.manual_seed(3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.rand(4, 2, 17, 23), torch.randint(3, (4, 17, 23))), batch_size=2)
    whole, split = make_model("unetplusplus", normalization="group"), make_model("unetplusplus", normalization="group")
    split.model.load_state_dict(whole.model.state_dict())
    options = dict(data=loader, optimizer="adamw", optimizer_kwargs={"weight_decay": .03, "betas": [.8, .95]},
                   lr=.001, verbose=False, progress_bar=False)
    whole.train(epochs=2, **options)
    split.train(epochs=1, save_to=tmp_path / "resume.pt", **options)
    resumed = Segmenter.load(tmp_path / "resume.pt", device="cpu")
    resumed.train(data=loader, epochs=1, resume_from=tmp_path / "resume.pt", verbose=False, progress_bar=False)
    for a, b in zip(whole.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="optimizer_kwargs"):
        resumed.train(data=loader, resume_from=tmp_path / "resume.pt", optimizer_kwargs={"weight_decay": .2})


def test_optimizer_kwargs_validation_and_config(tmp_path):
    model = make_model("unet")
    config = TrainingConfig(optimizer="sgd", optimizer_kwargs={"momentum": .5, "weight_decay": .01})
    config.save(tmp_path / "train.json")
    assert TrainingConfig.load(tmp_path / "train.json") == config
    optimizer = model._make_optimizer(config.optimizer, .01, config.optimizer_kwargs)
    assert optimizer.param_groups[0]["momentum"] == .5
    for kwargs in ({"lr": .1}, {"params": []}, {"unknown": 1}):
        with pytest.raises(ModelError):
            model._make_optimizer("adam", .01, kwargs)
    with pytest.raises(ModelError):
        model._make_optimizer(optimizer, .01, {"weight_decay": .1})
