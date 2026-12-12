import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from bicbioseg import ExperimentConfig, Segmenter, SegmenterConfig, create_dataset_split
from bicbioseg.exceptions import InferenceError
from bicbioseg.imageops.convert_images import ConvertImage
from bicbioseg.utils.augmentation import AugmentImages
from bicbioseg.utils.load_data import BiosegDataset
from bicbioseg.utils.preprocessing import image_tensor


@pytest.fixture
def model():
    return Segmenter(
        image_size=(16, 24), device="cpu",
        model_kwargs={"base_channels": 2, "num_decoder_blocks": 1},
    )


def test_cropping_transform_keeps_training_image_and_mask_aligned(model):
    mask = np.zeros((16, 24), np.uint8)
    mask[:, 8:16] = 255
    image = np.repeat(mask[..., None], 3, axis=-1)
    transformed = {}

    def crop(image, mask):
        image, mask = AugmentImages.random_crop(image, mask, crop_size=(8, 12))
        transformed.update(image=image, mask=mask)
        return image, mask

    dataset = BiosegDataset([image], [mask], image_size=(16, 24), transform=crop)
    inputs, target = dataset[0]
    assert inputs.shape[-2:] == target.shape == (16, 24)
    np.testing.assert_array_equal(
        target.numpy(), cv2.resize(transformed["mask"], (24, 16), interpolation=cv2.INTER_NEAREST)
    )
    torch.testing.assert_close(inputs, image_tensor(transformed["image"], (16, 24)))
    assert model.validate_setup((inputs[None], target[None]), backward=True)["ok"]


def test_transform_cannot_silently_misalign_image_and_mask():
    dataset = BiosegDataset(
        [np.zeros((16, 24, 3), np.uint8)], [np.zeros((16, 24), np.uint8)],
        image_size=(16, 24), transform=lambda image, mask: (image[:8], mask),
    )
    with pytest.raises(ValueError, match="matching 2D mask"):
        dataset[0]


@pytest.mark.parametrize("stems", [("cell", "cell_mask"), ("cell_region", "cell_mask_region")])
def test_threshold_tuning_preserves_exact_source_stems(model, tmp_path, monkeypatch, stems):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    seen = []
    for index, stem in enumerate(stems):
        assert cv2.imwrite(str(images / f"{stem}.png"), np.zeros((16, 24, 3), np.uint8))
        assert cv2.imwrite(str(masks / f"{stem}.png"), np.full((16, 24), index * 255, np.uint8))

    def predict(path, return_raw=False):
        seen.append(Path(path).stem)
        probability = np.full((16, 24), 0.1 if Path(path).stem == stems[0] else 0.9)
        return None, None, probability, None

    monkeypatch.setattr(model, "_predict_single_image", predict)
    result = model.find_best_threshold(images, masks, thresholds=[0.5])
    assert result["best_score"] == 1.0
    assert sorted(seen) == sorted(stems)


def test_threshold_tuning_reports_unreadable_masks(model, tmp_path, monkeypatch):
    image, mask = tmp_path / "image" / "cell.png", tmp_path / "mask" / "cell.png"
    image.parent.mkdir()
    mask.parent.mkdir()
    assert cv2.imwrite(str(image), np.zeros((16, 24, 3), np.uint8))
    mask.write_text("invalid image")
    monkeypatch.setattr(
        model, "_predict_single_image", lambda *args, **kwargs: (None, None, np.zeros((16, 24)), None)
    )
    with pytest.raises(InferenceError, match="Could not read mask"):
        model.find_best_threshold([image], [mask], thresholds=[0.5])


@pytest.mark.parametrize("stem", ["cell", "cell_mask_region"])
@pytest.mark.parametrize("suffix", ["", "_mask"])
def test_failure_export_preserves_all_three_source_files(tmp_path, stem, suffix):
    image_dir, mask_dir, pred_dir = (tmp_path / name for name in ("images", "masks", "predictions"))
    for directory in (image_dir, mask_dir, pred_dir):
        directory.mkdir()
    sources = {
        "images": (image_dir / f"{stem}.png", np.full((8, 8, 3), 128, np.uint8)),
        "masks": (mask_dir / f"{stem}.png", np.full((8, 8), 255, np.uint8)),
        "predictions": (pred_dir / f"{stem}{suffix}.png", np.zeros((8, 8), np.uint8)),
    }
    for path, array in sources.values():
        assert cv2.imwrite(str(path), array)
    output = tmp_path / "worst"
    rows = Segmenter.find_worst_predictions(pred_dir, mask_dir, images=image_dir, save_to=output)
    assert rows[0]["dice"] == 0
    case = output / f"rank_1_{stem}{suffix}"
    for kind, (source, _) in sources.items():
        assert (case / kind / source.name).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("group_count", [1, 5])
@pytest.mark.parametrize("ratios", [(0, 0, 1), (0, 1, 0), (0, 0.5, 0.5), (1, 0, 0), (0.8, 0.1, 0.1)])
def test_dataset_split_respects_zero_ratios_and_keeps_groups_together(tmp_path, group_count, ratios):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for group in range(group_count):
        for patch in range(2):
            name = f"field{group}_p0_{patch}.png"
            for directory in (images, masks):
                assert cv2.imwrite(str(directory / name), np.zeros((8, 8), np.uint8))
    output = Path(create_dataset_split(images, masks, save_to=tmp_path / "split", split=ratios, progress=False))
    found = []
    group_splits = {}
    for split, ratio in zip(("train", "validate", "test"), ratios):
        paths = list((output / split / "images").glob("*.png"))
        if ratio == 0:
            assert not paths
        for path in paths:
            group = path.stem.split("_p")[0]
            assert group_splits.setdefault(group, split) == split
        found.extend(path.name for path in paths)
    assert len(found) == len(set(found)) == 2 * group_count


@pytest.mark.parametrize("frame_count", [1, 3])
@pytest.mark.parametrize("return_array", [False, True])
def test_tiff_can_return_and_save_frames_together(tmp_path, frame_count, return_array):
    frames = [Image.fromarray(np.full((8, 12, 3), index * 50, np.uint8)) for index in range(frame_count)]
    source = tmp_path / "stack.tif"
    frames[0].save(source, save_all=True, append_images=frames[1:])
    output = tmp_path / "frames"
    result, _ = ConvertImage.tiff_extract_frames(
        source, return_array=return_array, save_image=True, save_image_location=output
    )
    saved = sorted(output.glob("*.png"))
    assert len(saved) == frame_count
    if return_array:
        assert isinstance(result, np.ndarray)
        assert result.shape == ((frame_count, 8, 12, 3) if frame_count > 1 else (8, 12, 3))
    for path, expected in zip(saved, frames):
        with Image.open(path) as frame:
            np.testing.assert_array_equal(np.asarray(frame), np.asarray(expected))


@pytest.mark.parametrize("config_type", [SegmenterConfig, ExperimentConfig])
@pytest.mark.parametrize("image_size,expected", [(32, (32, 32)), ([32, 48], (32, 48))])
def test_config_image_size_loading_matches_constructor(tmp_path, config_type, image_size, expected):
    payload = {"image_size": image_size}
    if config_type is ExperimentConfig:
        payload.update(images="images", masks="masks")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    assert config_type(**payload).image_size == expected
    assert config_type.from_dict(payload).image_size == expected
    assert config_type.load(path).image_size == expected
