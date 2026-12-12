# UNet++

[All models](README.md) · [Main guide](../../README.md)

Architecture: `unetplusplus`; aliases: `unet++`, `unetpp`.
This independent 2D implementation follows the nested dense skip topology in
[Zhou et al. (2018)](https://arxiv.org/abs/1807.10165). It supports binary and
multiclass segmentation and any positive input channel count. No extra dependency
or pretrained weights are required. This is a configurable implementation, not a
claim to reproduce the paper's training results.

Each nested node concatenates all preceding nodes at its resolution with an
upsampled node from the next coarser resolution. Upsampling is bilinear with
`align_corners=False`, explicitly matching the skip's size for odd inputs.

| Option | Default | Meaning |
| --- | --- | --- |
| `widths` | `(16, 32, 64, 128, 256)` | Two to six positive stage widths, finest to coarsest. Depth is length minus one. |
| `normalization` | `"batch"` | `batch`, `instance`, `group`, or `none`. |
| `norm_groups` | `8` | GroupNorm uses gcd(target, stage width) groups. |
| `activation` | `"relu"` | `relu`, `gelu`, or `silu`. |
| `dropout` | `0.0` | Dropout2d after each double-convolution block, in [0, 1). |
| `residual` | `False` | Optional projected residual blocks; an ablation beyond the default nested topology. |
| `deep_supervision` | `False` | Train all full-resolution nested output heads. |

Each input dimension must be at least `2**(len(widths)-1)`. BatchNorm needs
multiple values per channel in training; InstanceNorm needs multiple spatial
values even in evaluation. GroupNorm needs multiple values per group. Avoid a
1x1 bottleneck with a single value per group.

Deep supervision returns `{"logits": final, "aux_logits": [...]}` in training.
There are `len(widths)-2` auxiliary heads ordered shallow to deep. Evaluation
always returns the deepest head's logits. Head averaging and inference pruning
from UNet++ research are not implemented. Dense skip paths use more memory than
plain U-Net; compare parameter counts as well as channel widths.

## Research example

```python
from bicbioseg import Segmenter, SegmenterConfig, TrainingConfig, set_seed

set_seed(42)
model_config = SegmenterConfig(
    architecture="unetplusplus", in_channels=1, num_classes=3,
    image_size=(256, 256), loss="cross_entropy",
    model_kwargs={
        "widths": [32, 64, 128, 256],
        "normalization": "group", "norm_groups": 8,
        "activation": "gelu", "dropout": 0.1,
        "residual": False, "deep_supervision": True,
    },
)
training = TrainingConfig(
    epochs=100, batch_size=2, accumulation_steps=4,
    optimizer="adamw", lr=3e-4,
    optimizer_kwargs={"weight_decay": 0.01, "betas": [0.9, 0.999]},
    scheduler="cosine", scheduler_kwargs={"T_max": 100},
    aux_loss_weights=[0.2, 0.4], max_grad_norm=1.0,
    experiment_dir="runs", run_name="nested_groupnorm_seed42",
)
model_config.save("model.json")
training.save("training.json")
model = Segmenter.from_config(model_config)
model.validate_setup(backward=True)
model.train(data="prepared_dataset", config=training)
```

For a matched U-Net or CAttention U-Net experiment, replace `widths` with
`base_channels=32, num_decoder_blocks=3`. The block options are shared, but
auxiliary heads are ordered coarse to fine for these two models. Default U-Net
and CAttention U-Net settings retain their previous parameter names and shapes.

Change one factor at a time, hold patient-level splits fixed, repeat across seeds,
and report variability alongside aggregate metrics. These controls enable
ablations; they do not establish improved accuracy without dataset experiments.

Direct use: `from bicbioseg.models import UNetPlusPlus`, with constructor
arguments `in_channels` and `n_classes`. Outputs are raw NCHW logits.
