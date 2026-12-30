# nephos
[![CI](https://github.com/Fonta1/nephos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fonta1/nephos/actions/workflows/ci.yml)

Cloud segmentation in Sentinel-2 images. Two questions:

1. Do the 13 Sentinel-2 bands segment clouds better than RGB alone?
2. Does the answer hold in places the model has never seen at training time?

**Short answer:** yes to the first, and partly to the second. The 13 bands score higher on every class, most clearly on cloud shadow, although on thin cloud the gain is within the spread between seeds. On new places, the gain holds for shadow and clear sky, while for thick and thin cloud it is within that spread. In addition, 56% of the benchmark's test patches overlap with training patches, but there is no clear evidence that this inflates the scores.

## Results

![F1 on the validation set for each class, 13 bands and RGB](figures/f1_by_class.png)

*F1 on the validation set during training, mean ± standard deviation over 5 seeds.*

Test set, 551 patches, mean ± standard deviation over 5 seeds:

| Metric | Input | Clear | Thick cloud | Thin cloud | Shadow |
| --- | --- | --- | --- | --- | --- |
| F1 | 13 bands | 0.889 ± 0.002 | 0.878 ± 0.003 | 0.597 ± 0.020 | 0.695 ± 0.008 |
| F1 | RGB | 0.870 ± 0.005 | 0.863 ± 0.009 | 0.572 ± 0.018 | 0.633 ± 0.036 |
| MCC | 13 bands | 0.776 ± 0.005 | 0.831 ± 0.004 | 0.546 ± 0.018 | 0.667 ± 0.004 |
| MCC | RGB | 0.737 ± 0.011 | 0.810 ± 0.013 | 0.521 ± 0.018 | 0.605 ± 0.024 |

- **Shadow gains most** from the extra bands (+0.06 in both metrics) and thick cloud least. On thin cloud, the difference is within the spread between seeds.
- **Thin cloud is the hardest class** for both models. With longer training, RGB catches up with the 13 bands on this class, but not on shadow.

### Overlapping patches and new places

MCC on the test patches that overlap with training patches (less than 5 km, 310 patches) and on new places (more than 10 km, 241 patches):

| Input | Patches | Clear | Thick cloud | Thin cloud | Shadow |
| --- | --- | --- | --- | --- | --- |
| 13 bands | overlapping | 0.781 ± 0.002 | 0.844 ± 0.003 | 0.564 ± 0.017 | 0.672 ± 0.006 |
| 13 bands | new places | 0.770 ± 0.010 | 0.814 ± 0.007 | 0.525 ± 0.023 | 0.661 ± 0.003 |
| 13 bands | gap, 95% interval | -0.022 to +0.043 | +0.002 to +0.059 | -0.029 to +0.105 | -0.036 to +0.056 |
| RGB | overlapping | 0.737 ± 0.011 | 0.816 ± 0.012 | 0.530 ± 0.017 | 0.605 ± 0.024 |
| RGB | new places | 0.737 ± 0.011 | 0.803 ± 0.015 | 0.511 ± 0.025 | 0.606 ± 0.025 |
| RGB | gap, 95% interval | -0.039 to +0.043 | -0.019 to +0.047 | -0.053 to +0.097 | -0.054 to +0.053 |

- **The gain on shadow and clear sky remains on new places:** MCC is 0.661 with 13 bands against 0.606 with RGB for shadow, and 0.770 against 0.737 for clear sky. For thick and thin cloud, the ranges overlap.
- **There is no clear effect of the overlap.** Seven of the eight 95% bootstrap intervals include zero, and the eighth excludes it only narrowly.

## Data checks

The data is Cloud-S2 from [Copernicus-Bench](https://huggingface.co/datasets/wangyi111/Copernicus-Bench), derived from [CloudSEN12+](https://pmc.ncbi.nlm.nih.gov/articles/PMC11399688) and loaded with [TorchGeo](https://github.com/torchgeo/torchgeo). It has 1,699 training, 567 validation and 551 test patches, with four classes.

- **Padding labelled as clear.** Every patch is padded from 509 × 509 to 512 × 512 pixels with zeros, and the mask marks these pixels as clear. Here they are ignored in training and evaluation.
- **Overlap between splits.** 310 of the 551 test patches (56%) and 335 of the 567 validation patches (59%) lie within 5 km of a training patch, about the width of one patch. Apart from the scene below, they show the same places on different dates. The official splits are used unchanged.
- **One scene labelled twice.** The same scene, from the same date, appears in both the training and the validation set, with slightly different masks along cloud edges and in small shadows. Even expert labels are ambiguous there.

![The same scene with its two masks](figures/two_masks.png)

## Method

- **Model:** TorchGeo's U-Net with a ResNet-18 encoder, trained from scratch on full patches.
- **Training:** cross-entropy loss and AdamW for 50 epochs, with the library's default settings and no tuning. Each run keeps the epoch with the lowest validation loss.
- **Repetitions:** 5 seeds for each input, 10 models in total.
- **Evaluation:** F1 and MCC of each class against the others, from one confusion matrix over all test pixels. The test set was used once, after all the models were trained.

## Limits

- One dataset, one architecture and no tuning. The scores are not meant to compete with the state of the art.
- Overlapping patches and new places are different images, so a gap between them would not prove that the overlap causes it.

## Next steps

- Train again without the training patches that overlap with the test set, and compare the scores on the same test patches. This would measure the effect of the overlap directly.
- Train on 256 × 256 tiles instead of full patches. Batches would be more varied, but shadows can fall outside the tile that contains their cloud.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB of memory.

```bash
uv sync
```

Download `cloud_s2.zip` (5.4 GB) from [Copernicus-Bench](https://huggingface.co/datasets/wangyi111/Copernicus-Bench) into `data/`. TorchGeo extracts it on first use.

Train all 10 models, 13 bands and RGB with seeds 0 to 4 (about 50 minutes each on an RTX 5060):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_seeds.ps1
```

Or train a single one, with `--bands all` or `--bands rgb`:

```bash
uv run python scripts/train_reference.py --bands all --seed 0
```

When all 10 models are trained, run `notebooks/01_explore.ipynb`, which also saves the distances between patches, then evaluate and open `notebooks/02_results.ipynb`:

```bash
uv run python scripts/evaluate.py --split test
```

The lock file installs PyTorch with CUDA on Windows and the CPU build elsewhere. To train on Linux, change the PyTorch index in `pyproject.toml`.

Run the tests with `uv run pytest`.