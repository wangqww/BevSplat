# BevSplat

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-4b44ce.svg)](https://arxiv.org/abs/2502.09080)
[![arXiv](https://img.shields.io/badge/arXiv-2502.09080-b31b1b.svg)](https://arxiv.org/abs/2502.09080)
[![Python 3.10-3.11](https://img.shields.io/badge/Python-3.10--3.11-3776ab.svg)](pyproject.toml)
[![PyTorch 2.4.1 + CUDA 11.8](https://img.shields.io/badge/PyTorch-2.4.1%20%2B%20CUDA%2011.8-ee4c2c.svg)](pyproject.toml)

Official PyTorch implementation of **[Resolving Height Ambiguity via Feature-Based Gaussian Primitives for Weakly-Supervised Cross-View Localization](https://arxiv.org/abs/2502.09080)** (NeurIPS 2025).

## What is BevSplat?

BevSplat localizes a ground-level camera (monocular perspective on **KITTI** or 360° equirectangular panorama on **VIGOR**) against an overhead satellite image using only weak pose supervision. Conventional ground-to-BEV projections assume a flat ground plane, causing severe geometric distortion whenever buildings, trees, or vehicles rise above ground height (**height ambiguity**). BevSplat resolves this by lifting frozen DINOv2 + FiT3D ground features (refined by a DPT head) together with metric depth priors into per-pixel 3D **Feature Gaussian** primitives, splatting those semantic features directly onto an orthographic Bird's-Eye View (BEV) plane via custom differentiable CUDA rasterizers, and matching the resulting BEV feature map against satellite features for 3-DoF (KITTI) or 2-DoF (VIGOR) pose estimation.

## Method pipeline

```text
Ground View                                           Overhead View
-----------                                           -------------
Ground Image                                          Satellite Image
(KITTI 256x1024 / VIGOR 360 pano)                     (512x512 -> 128x128)
      |                                                       |
      +---> [ Sky Mask + Metric Depth Prior ]                 |
      |     (Depth Anything / UniK3D)                         v
      v                                               DINOv2 + FiT3D (frozen)
DINOv2 + FiT3D (frozen)                                       |
      |                                                       v
      v                                               DPT Head -> Satellite Features
DPT Head -> Ground Features & Confidence                      |
      |                                                       |
      v                                                       |
Per-Pixel 3D Feature Gaussian Encoder                         |
(Np=3 Gaussians/pixel: 3D offsets, scales,                    |
 rotations, opacities + semantic features)                    |
      |                                                       |
      +--- [KITTI: Stage-0 Rotation Pre-Head (3-DoF)]         |
      v                                                       |
Orthographic BEV Feature Splatting (CUDA)                     |
(feat_gaussian / pano_gaussian_feat -> 128x128 BEV)           |
      |                                                       |
      +------------------------+------------------------------+
                               v
                Cross-View Feature Correlation
                               |
                               v
         Pose Estimation: KITTI 3-DoF (r=10 deg) / VIGOR 2-DoF (r=0 deg)
```

## Verified benchmark results

All numbers below are verified released-checkpoint evaluations on the preserved prepared corpora (exact full-precision values, split sizes, and checkpoint SHA256 identities live in [configs/reproduction-reference.json](configs/reproduction-reference.json)). **GPS0** disables the GPS loss; **GPS1** enables it.

### KITTI (3-DoF, native `rotation_range=10` ±10° heading protocol)

| Weight | Split | N | Position mean (m) | Position median (m) | Heading mean (°) | Heading median (°) |
|---|---|---:|---:|---:|---:|---:|
| GPS0 (`KITTI_no_GPS.pth`) | test1 (Same-Area) | 3773 | 5.686 | 2.751 | 0.213 | 0.188 |
| GPS0 (`KITTI_no_GPS.pth`) | test2 (Cross-Area) | 7542 | 6.753 | 2.970 | 0.188 | 0.165 |
| GPS1 (`KITTI_GPS.pth`) | test1 (Same-Area) | 3773 | 2.840 | 1.882 | 0.213 | 0.188 |
| GPS1 (`KITTI_GPS.pth`) | test2 (Cross-Area) | 7542 | 5.874 | 2.388 | 0.188 | 0.165 |

Strict heading error `<1°` is **99.89%** on test1 and **100%** on test2 for both weights. An optional aligned-heading (`rotation_range=0`) translation comparison is described separately in [kitti_main/README.md](kitti_main/README.md#4-download-weights-and-evaluate).

### VIGOR (2-DoF, `rotation_range=0`, corrected/crop E2 official test)

| Model | N | Mean (m) | Median (m) | <1 m (%) | <3 m (%) | <5 m (%) |
|---|---:|---:|---:|---:|---:|---:|
| Same/GPS0 | 52605 | 3.1164 | 1.4841 | 31.2423 | 75.8426 | 86.0565 |
| Same/GPS1 | 52605 | 2.6241 | 1.2852 | 38.0705 | 79.8973 | 89.0980 |
| Cross/GPS0 | 53694 | 3.0487 | 1.4183 | 31.8937 | 81.9552 | 87.8813 |
| Cross/GPS1 | 53694 | 2.6637 | 1.2178 | 39.6823 | 84.8288 | 89.9654 |

These four VIGOR E2 models use explicit `--model_behavior corrected --translation_origin crop` and are separate from historical paper checkpoints. Separate internal validation metrics are recorded in [configs/reproduction-reference.json](configs/reproduction-reference.json).

## Quick start

Choose the workflow that matches your goal:

| Path | Goal | What you need | Follow |
|---|---|---|---|
| **(A) Evaluate released checkpoints *(fastest)*** | Reproduce the verified KITTI / VIGOR numbers above without preprocessing or training | Shared env + public constructor assets + prepared dataset archive + released `.pth` weights | [Reproduce published weights](#reproduce-the-published-weight-results) · [KITTI quickstart](kitti_main/README.md#prepared-data-evaluation-quickstart) · [VIGOR quickstart](vigor_main/README.md#quick-start-evaluate-the-released-vigor-models) |
| **(B) Preprocess raw datasets** | Build sky-masked RGB and metric depth from raw KITTI or VIGOR imagery | Raw datasets + verified split lists + separate Depth Anything / UniK3D preprocessing env | [KITTI data prep](kitti_main/README.md#2-prepare-the-data) · [VIGOR data prep](vigor_main/README.md#2-prepare-the-data) · [Preprocessing details](docs/data-preparation.md) |
| **(C) Train from scratch** | Train KITTI Stage-1 (and optional legacy Stage-0) or VIGOR 15-epoch E2 models | Shared env + public constructor assets + prepared dataset | [KITTI training](kitti_main/README.md#5-train-the-models) · [VIGOR training](vigor_main/README.md#5-train-the-models) |

| Dataset | Models | Evaluation | Complete reproduction guide |
|---|---|---|---|
| KITTI | GPS0 / GPS1; each model tests both areas | test1: Same-Area; test2: Cross-Area | [KITTI guide](kitti_main/README.md) |
| VIGOR | Same/Cross-Area × GPS0/GPS1 | Separate internal validation and official test | [VIGOR guide](vigor_main/README.md) |

See [required files and their roles](docs/reproduction-files.md) for every dataset input, preprocessing model, initialization asset, localization checkpoint, configuration entry, and result file. Downloaded localization weights skip training, but they still require prepared data and public model-construction assets.

### Reproduce the published-weight results

1. Download the matching complete **prepared dataset**: [KITTI](https://drive.google.com/drive/folders/1jYinXNmEzcUO3JBiAHtrlF9AUOtljc2v) or [VIGOR](https://drive.google.com/drive/folders/1TVEwjSp-FFWL-c6hh-bMbrKgcCvX4c8Q), including its historical masked RGB and depth. Both archives are uploaded and verified; follow [checksum and restoration instructions](docs/reproduction-files.md#prepared-dataset-downloads). If you already have the matching prepared corpus, use it directly.
2. Install the shared environment and public model-construction assets in [Install the environment](#install-the-environment).
3. Configure dataset/output environment variables (`KITTI_ROOT`/`KITTI_CKPT_ROOT` or `VIGOR_ROOT`/`VIGOR_CKPT_ROOT` — no source edits required) and verify localization weight SHA256 checksums using [configs/kitti-checkpoints.sha256](configs/kitti-checkpoints.sha256) or [checkpoints/SHA256SUMS](checkpoints/SHA256SUMS).
4. Run the guide's evaluation block: **KITTI uses `rotation_range=10`** and tests both areas with each of two weights; **VIGOR uses corrected/crop behavior with `rotation_range=0`** and four area/GPS-specific weights.

Using prepared data and released weights skips localization training and the Depth Anything / UniK3D / RGB-generation steps. Keep the archived historical inputs unchanged. [Expected results and weight identities](configs/reproduction-reference.json) provide the reference for all six models; [file roles](docs/reproduction-files.md) distinguish data, constructor assets, and localization weights.

## Install the environment

### Tested environment and resource matrix

| Component | Tested / Supported Configuration | Notes |
|---|---|---|
| **OS** | **Linux** (officially tested) | Windows has partial MSVC CUDA header/build portability (`#ifdef _WIN32` math guards, CUDA `>= 12.0` `/Zc:preprocessor`, and removal of case-colliding `models/dino_Fit.py` via PR #5); end-to-end Windows training/eval is not officially validated |
| **Python** | **3.10 – 3.11** (verified on **3.10.13**) | `requires-python = ">=3.10,<3.12"` in [pyproject.toml](pyproject.toml) |
| **PyTorch & CUDA** | **PyTorch 2.4.1**, **torchvision 0.19.1**, **CUDA 11.8** | Matching CUDA toolkit/`nvcc` required to compile rasterizers |
| **Python deps** | `uv sync` ([pyproject.toml](pyproject.toml)) or `pip install -r requirements-vigor.txt` | Both files are synced (`huggingface-hub`, `safetensors`, `tqdm` included); optional `uv sync --extra legacy` adds `scikit-learn` / `plyfile` for legacy Stage-0 / export scripts |
| **CUDA extensions** | `bash scripts/bootstrap_cuda.sh` | Vendors GLM `0.9.9.8` and builds both `feat_gaussian` (KITTI) and `pano_gaussian_feat` (VIGOR) |
| **GPU** | Single NVIDIA GPU (verified on RTX 4090 24 GB) | Batch size 8, float32 |
| **Disk (KITTI)** | **701.5 GB** compressed archive (164 volumes) / **~860 GB** extracted | Plus ~1.7 GB public constructor assets, ~1.2 GB per checkpoint, and eval outputs |
| **Disk (VIGOR)** | **275.8 GB** compressed archive (65 volumes) / **~387 GB** extracted | Plus ~1.7 GB public constructor assets, ~1.25 GB per checkpoint, and eval outputs |

The released KITTI and current VIGOR models were evaluated in the author's existing Linux environment with Python **3.10.13**, PyTorch **2.4.1**, torchvision **0.19.1**, and CUDA **11.8**. A complete clean-machine installation and raw-data rebuild has not been verified end to end.

### Setup steps

**Option 1 — `uv` (recommended, uses [pyproject.toml](pyproject.toml) pinned to `cu118`):**

```bash
git clone https://github.com/wangqww/BevSplat.git
cd BevSplat
uv sync --python 3.10
source .venv/bin/activate
bash scripts/bootstrap_cuda.sh
python -c "import feat_gaussian, pano_gaussian_feat; print('extensions imported')"
```

*(For optional legacy KITTI Stage-0 pretraining with `train_KITTI_weak_nips.py`, include `scikit-learn` via `uv sync --python 3.10 --extra legacy`.)*

**Option 2 — `conda` + `pip` (uses [requirements-vigor.txt](requirements-vigor.txt)):**

```bash
git clone https://github.com/wangqww/BevSplat.git
cd BevSplat
conda create -n bevsplat python=3.10.13 -y
conda activate bevsplat
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-vigor.txt
bash scripts/bootstrap_cuda.sh
python -c "import feat_gaussian, pano_gaussian_feat; print('extensions imported')"
```

### Public initialization assets and environment variables

Follow [public dependencies](docs/public-dependencies.md) to obtain the pinned FiT3D/DINO code and all five public model assets, with SHA256 checksums. Then configure paths in each new shell — **no source code editing is required** for either KITTI or VIGOR:

```bash
# Public backbone code and local caches (shared by KITTI and VIGOR)
export BEVSPLAT_FIT3D_REPO="$PWD/external/FiT3D"
export BEVSPLAT_DINO_REPO="$PWD/external/dino"
export TORCH_HOME="$PWD/.cache/torch"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1

# Dataset and output paths (set the pair for your target dataset)
export KITTI_ROOT=/absolute/path/to/KITTI
export KITTI_CKPT_ROOT="$PWD/outputs/kitti"     # default: ./outputs/kitti
export VIGOR_ROOT=/absolute/path/to/VIGOR
export VIGOR_CKPT_ROOT="$PWD/outputs/vigor"     # default: ./outputs/vigor

# Optional DataLoader worker overrides (VIGOR defaults to a safe CPU-bounded <= 16)
# export KITTI_NUM_WORKERS=4
# export VIGOR_NUM_WORKERS=16

python -m kitti_main.train --help
python -m vigor_main.train --help
```

Both KITTI (`backbone/backbone_dino_nips.py`, `backbone/backbone_resnet.py`) and VIGOR (`backbone/backbone_pano*.py`) honor `BEVSPLAT_DINO_REPO` via `models/public_pretrained.py`. Optional `models/dune.py` supports `BEVSPLAT_DUNE_REPO`. Use separate compatible environments for Depth Anything and UniK3D preprocessing so their dependencies do not conflict with localization dependencies.

## Repository map

| Path | Role | Status |
|---|---|---|
| [kitti_main/](kitti_main/README.md) | Official KITTI 3-DoF training, evaluation, model, loss, config, and guide | Active |
| [vigor_main/](vigor_main/README.md) | Official VIGOR 2-DoF (corrected/crop E2) training, evaluation, model, loss, config, and guide | Active |
| `models/`, `gaussian/`, `backbone/`, `dataLoader/` | Shared backbones (`dino_fit.py`, `public_pretrained.py`, `dpt_single.py`, `swin_transformer.py`, `VGGW.py`), 3D Feature Gaussian encoders, and KITTI/VIGOR datasets | Active core |
| `vis_gaussian_feat.py`, `vis_gaussian_pano.py`, `data_utils.py`, `jacobian.py` | Orthographic BEV splatting wrappers, KITTI/satellite geometry helpers, and differentiable grid sampling | Active core |
| `feature_gaussian/`, `pano_feature_gaussian/` | Custom differentiable CUDA 3D Feature Gaussian rasterizers (`feat_gaussian` for KITTI, `pano_gaussian_feat` for VIGOR) | Active CUDA extensions |
| `scripts/` | CUDA rasterizer bootstrap (`bootstrap_cuda.sh`), KITTI RGB helper (`prepare_kitti_rgb.py`), VIGOR depth bridge (`prepare_vigor_depth.py`) | Active tooling |
| `configs/`, `checkpoints/` | Reference metrics ([reproduction-reference.json](configs/reproduction-reference.json)), asset/label/checkpoint SHA256 manifests ([kitti-checkpoints.sha256](configs/kitti-checkpoints.sha256), [corrected-e2-manifest.json](checkpoints/corrected-e2-manifest.json), [SHA256SUMS](checkpoints/SHA256SUMS)) | Manifests |
| `docs/` | [File inventory](docs/reproduction-files.md), [preprocessing details](docs/data-preparation.md), [public dependencies](docs/public-dependencies.md) | Documentation |
| `tests/`, [.github/workflows/ci.yml](.github/workflows/ci.yml) | CPU regression tests (`test_vigor_*.py`, `test_kitti_rgb.py`, `test_legacy_kitti_and_dune.py`, `test_windows_portability.py`, `test_repro_portability.py`) and automated GitHub Actions CPU CI | Testing & CI |
| [legacy/](legacy/README.md) | Archived unreferenced historical experiments (`kitti_seq/`, `kitti_weather/`, `baselines/`, `unused/`) | Archived |
| `train_KITTI_weak_nips.py`, `train_vigor_2DoF.py`, `models/models_vigor.py`, `models/dune.py` | Coupled historical files kept in place for optional KITTI Stage-0 pretraining (`train_KITTI_weak_nips.py`), existing regression tests, and optional DUNE hub support | Coupled legacy |

*(Unused historical Oxford dataset files were removed to keep the repository lightweight and can be restored from git history at commit `def2b53`; see [legacy/README.md](legacy/README.md).)*

## What has been reproduced

| Item | Current evidence | Remaining limit |
|---|---|---|
| VIGOR released models | All four fixed final checkpoints, independent validation/test endpoints, and weight identities verified on the author's existing corpus; [measured test results](vigor_main/README.md#6-results-and-verification) | Regenerated masked JPEG/depth NPY files have not been compared file by file with that historical corpus |
| KITTI released models | Both weight identities, complete 989-key loading, and full test1/test2 results verified with ±10° heading perturbations; [measured results](kitti_main/README.md#6-results-and-verification) | Recorded results use preserved historical inputs; the optional new RGB recipe is not a bitwise reconstruction of those inputs |
| Fresh-machine reproduction | Pinned loading/preprocessing code, asset checksums, portable env-var overrides, CPU CI, explicit commands, and file roles documented | No complete clean-machine data rebuild plus KITTI/VIGOR training/test reproduction has been performed |

These references establish successful released-checkpoint evaluation on the author's prepared data. Matching split hashes alone does not establish matching RGB/depth bytes. The Git repository contains code and manifests; the [prepared KITTI and VIGOR downloads](docs/reproduction-files.md#prepared-dataset-downloads) provide the preserved corpora. The provider/preprocessing instructions remain available as an alternative way to build inputs.

## Focused CPU checks

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the CPU regression suite, linter, `--help` CLI smoke tests, and KITTI split checksum check on push and pull requests. Run locally on CPU with:

```bash
CUDA_VISIBLE_DEVICES= python -B -m pytest -v -rs
```

Or run targeted `unittest` suites without `pytest`:

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s tests -p 'test_vigor_*.py' -v
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s tests -p 'test_kitti_rgb.py' -v
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s tests -p 'test_repro_portability.py' -v
```

Some VIGOR checks require GPU / internal experiment controllers and skip cleanly by default on CPU.

## FAQ

- **Why 3D Feature Gaussian Splatting instead of RGB 3DGS -> BEV RGB -> DINOv2?**
  Extracting DINOv2 features directly on the ground/panoramic image before splatting outperforms RGB-first projection: DINOv2 handles ground and equirectangular distortions robustly, whereas splatting RGB pixels first creates sparse projected BEV pixels that degrade downstream convolutional DPT heads.
- **How do I relocate datasets, outputs, or Torch/HF caches for offline execution without editing source files?**
  Set `KITTI_ROOT`, `KITTI_CKPT_ROOT`, `KITTI_NUM_WORKERS`, `VIGOR_ROOT`, `VIGOR_CKPT_ROOT`, `VIGOR_NUM_WORKERS`, `BEVSPLAT_FIT3D_REPO`, `BEVSPLAT_DINO_REPO`, `BEVSPLAT_DUNE_REPO`, `TORCH_HOME`, `HF_HOME`, and `HF_HUB_OFFLINE=1` in your shell. Both KITTI and VIGOR backbones respect `BEVSPLAT_DINO_REPO`, and both entrypoints default checkpoint outputs under `./outputs/`.
- **Why does loading a downloaded `.pth` checkpoint fail with a ZIP / `PytorchStreamReader` error?**
  Interrupted or truncated OneDrive downloads produce incomplete `.pth` files. Always verify downloads first with `sha256sum -c configs/kitti-checkpoints.sha256` (KITTI) or `sha256sum -c checkpoints/SHA256SUMS` (VIGOR). Both `kitti_main.train --test 1` and `vigor_main.train --test 1` now fail fast if `--ckpt` is missing or points to a nonexistent path.
- **What is the current Windows support status?**
  Linux (Python 3.10–3.11, PyTorch 2.4.1, CUDA 11.8) is the officially supported environment. PR #5 added `#ifdef _WIN32` math constant fallbacks in both CUDA rasterizers, `/Zc:preprocessor` for Windows CUDA `>= 12.0` in both `setup.py` files, and removed the case-colliding `models/dino_Fit.py` file for clean Windows/macOS checkouts. End-to-end Windows builds and newer unpinned PyTorch/MSVC stacks (e.g., PyTorch 2.11) remain unverified.

## Citation and licenses

```bibtex
@article{wang2025bevsplat,
  title={BevSplat: Resolving height ambiguity via feature-based Gaussian primitives for weakly-supervised cross-view localization},
  author={Wang, Qiwei and Wu, Shaoxun and Shi, Yujiao},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={156668--156696},
  year={2025}
}
```

Preserve third-party notices. The CUDA rasterizers carry their own research/non-commercial terms: [feature_gaussian/LICENSE.md](feature_gaussian/LICENSE.md), [pano_feature_gaussian/LICENSE.md](pano_feature_gaussian/LICENSE.md). Public backbone code, weights, and datasets retain their upstream licenses; no blanket MIT grant is made here.
