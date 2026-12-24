# Mamba U-Net

[All models](README.md) · [Main guide](../../README.md)

Mamba U-Net scans image patches along rows and columns in both directions.
The decoder combines these features with encoder skips and expands the patches to the input size.
All presets start with random weights and use a portable PyTorch scan by default.

## Choose a preset

| `variant` | Stage widths | `d_state` | Maximum DropPath | Parameters |
| --- | --- | ---: | ---: | ---: |
| `"lite"` (default) | 32, 64, 128, 256 | 8 | 0 | 2.26 M |
| `"small"` | 64, 128, 256, 512 | 16 | 0.2 | 8.90 M |
| `"original"` | 96, 192, 384, 768 | 16 | 0.2 | 19.12 M |

Counts assume one input channel, three classes, and no auxiliary heads.
All three presets use two blocks at each of three encoder stages, the bottleneck, and three decoder stages.

`original` follows the [authors' configuration](https://github.com/ziyangwang007/Mamba-UNet/blob/main/code/configs/vmamba_tiny.yaml).
`small` uses the same architecture at reduced width.
Both take skip features before each encoder stage and normalize the bottleneck and final decoder outputs.
They use column-first patch merging, a bias-free 1×1 classifier, and the reference linear initialization.
The model repeats single-channel inputs across the three channels of the patch embedding.

`lite` preserves the earlier bicbioseg model and its saved weights.
It takes skip features after the encoder blocks, uses a native grayscale embedding for one-channel inputs,
and applies a linear classifier. The two extra normalization layers are absent in this preset.

## Create the model

```python
from bicbioseg import Segmenter

model = Segmenter(
    architecture="mamba_unet",
    image_size=(224, 224),
    in_channels=1,
    num_classes=3,
    model_kwargs={"variant": "original"},
)

small = Segmenter("mamba_unet", variant="small", in_channels=1, num_classes=3)
lite = Segmenter("mamba_unet", image_size=(256, 256), in_channels=1, num_classes=3,
                 model_kwargs={"base_channels": 32, "d_state": 8})
```

Use `mamba_unet`, `mamba-unet`, or `mambaunet` as the architecture name.
For the original example, one grayscale image produces logits of shape `(1, 3, 224, 224)`.
The preset selects the architecture. It does not change the optimizer, loss, training schedule, or image size.

## Configure the model

| Option | Default | Purpose and accepted values |
| --- | --- | --- |
| `variant` | `"lite"` | Select `"lite"`, `"small"`, or `"original"`. |
| `base_channels` | `None` | Use the preset width or override it with an integer of at least 2. Each subsequent stage doubles the width. |
| `depths` | `(2, 2, 2, 2)` | Four positive block counts for three encoder stages and the bottleneck. The decoder uses the first three counts in reverse order. |
| `d_state` | `None` | Use the preset state size or override it with a positive integer. |
| `expand` | `2` | Channel multiplier inside each block. Use a positive integer. |
| `drop_path_rate` | `None` | Use the preset maximum or set a value from 0 inclusive to 1 exclusive. Set 0 to disable stochastic depth. |
| `scan_backend` | `"torch"` | Choose `"torch"` or `"mamba_ssm"`. |
| `deep_supervision` | `False` | Set to `True` to add two auxiliary prediction heads during training. |

During training, DropPath randomly skips residual branches for individual samples.
The probability increases linearly from zero to the configured maximum at the bottleneck.
Each decoder stage uses the rates of the corresponding encoder stage. Evaluation disables DropPath.

## Load upstream weights

Use the `original` preset with its default dimensions and one or three input channels.
Download the [VMamba-Tiny epoch 292 checkpoint](https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth) separately.
Use the local file with the `model` from the original example.

```python
model.load_weights("vssmtiny_dp01_ckpt_epoch_292.pth")
model.save("mamba_initialized.pt")
restored = Segmenter.load("mamba_initialized.pt", device="cpu")
```

The loader copies the patch embedding, encoder, and bottleneck.
It also copies the matching encoder blocks into the decoder.
It ignores extra classification blocks and the ImageNet classifier.
The expansion layers, skip projections, final decoder normalization, and prediction heads retain their initial values.

For a full upstream Mamba-UNet segmentation checkpoint, set `num_classes` to match the checkpoint.
Pass the file to `model.load_weights(...)` in place of the classification checkpoint.
This also restores the decoder and main classifier. Optional auxiliary heads keep their initial weights.
Use `model.model.load_upstream_weights(state_dict)` for an in-memory upstream state dictionary.
After conversion, a bicbioseg checkpoint contains all model weights. Restoring it requires no upstream file.

## Choose the scan backend

The default PyTorch scan supports CPU, CUDA, and MPS. It recomputes each direction during backpropagation to reduce memory use.
For the optional grouped CUDA kernel, install a compatible [mamba-ssm build](https://github.com/state-spaces/mamba#installation).
Select `device="cuda"` and `scan_backend="mamba_ssm"` when you construct the segmenter.
This backend requires CUDA and the compiled selective scan extension.
Both backends use the same weights. To restore a CUDA scan checkpoint on CPU, keep its other model options.

```python
restored = Segmenter.load("cuda_model.pt", device="cpu",
                         model_kwargs={"variant": "original", "scan_backend": "torch"})
```

This example assumes the original preset with no other overrides.

## Inputs and outputs

For direct PyTorch use, import `MambaUNet` from `bicbioseg.models`.
The constructor defaults to `in_channels=3` and `n_classes=1`.
Input tensors use `(batch, channels, height, width)` with positive channel and spatial dimensions.
The model pads the height and width to multiples of 32 and crops the logits to the original size.

With deep supervision, training returns a dictionary with `logits` and `aux_logits`.
The two auxiliary heads operate at strides 16 and 8, in that order.
The model resizes both outputs to the input size.
Use two [auxiliary loss weights](../configuration/training.md#configure-auxiliary-losses) to change their contributions.
Evaluation returns only the main logits.

See the [model source](../../src/bicbioseg/models/mamba_unet.py) and the [Mamba-UNet paper](https://arxiv.org/abs/2402.05079).
