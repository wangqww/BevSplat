# Legacy & Historical Research Artifacts

This directory archives unreferenced experimental scripts, alternative dataset/baseline prototypes, and superseded helper modules from the development of **BevSplat**. Keeping them here declutters the repository root and active packages while preserving historical context.

> **Unsupported**: Files under `legacy/` are archived as-is (their original module import paths are not rewritten) and are **not** covered by CI or official reproduction guides. For official training and evaluation, use [`kitti_main/`](../kitti_main/README.md) and [`vigor_main/`](../vigor_main/README.md) (see the top-level [`README.md`](../README.md)).

## Subdirectory Contents

- **`kitti_seq/`** (6 files) — Historical multi-frame / sequential KITTI experiment prototype:
  - `train_KITTI_weak_seq.py`
  - `KITTI_dataset_seq.py` (originally `dataLoader/KITTI_dataset_seq.py`)
  - `encoder_feat_seq.py` (originally `gaussian/encoder_feat_seq.py`)
  - `models_kitti_seq.py` (originally `models/models_kitti_seq.py`)
  - `transformer.py`
  - `vis_gaussian_seq.py`
- **`kitti_weather/`** (4 files) — Historical KITTI weather-robustness evaluation scripts and split lists:
  - `train_KITTI_weak_weather.py`
  - `KITTI_dataset_weather.py` (originally `dataLoader/KITTI_dataset_weather.py`)
  - `test1_files_weather.txt` (originally `dataLoader/test1_files_weather.txt`)
  - `test2_files_weather.txt` (originally `dataLoader/test2_files_weather.txt`)
- **`baselines/`** (4 files) — Superseded cross-view localization baseline implementations (OrienterNet / VFA / BEV projection):
  - `models_kitti_orienternet.py` (originally `models/models_kitti_orienternet.py`)
  - `bev_projection.py` (originally `models/bev_projection.py`)
  - `feature_extractor.py` (originally `models/feature_extractor.py`)
  - `models_kitti_vfa.py` (originally `models/models_kitti_vfa.py`)
- **`unused/`** (12 files) — Unreferenced helper modules, early prototypes, and superseded encoders/losses:
  - `VGG.py`
  - `ply_export.py`
  - `KITTI_dataset_Metirc3d.py` (originally `dataLoader/KITTI_dataset_Metirc3d.py`)
  - `pers.py` (originally `dataLoader/pers.py`)
  - `utils.py` (originally `dataLoader/utils.py`)
  - `discriminator.py` (originally `gaussian/discriminator.py`)
  - `encoder_feat.py` (originally `gaussian/encoder_feat.py`)
  - `gaussian_feature_extractor.py` (originally `gaussian/gaussian_feature_extractor.py`)
  - `local_loss.py` (originally `gaussian/local_loss.py`)
  - `dino.py` (originally `models/dino.py`)
  - `dino_feat.py` (originally `models/dino_feat.py`)
  - `model_utils.py` (originally `models/model_utils.py`)

## Legacy Files Intentionally Kept In Place

Several older modules remain outside `legacy/` because active workflows or regression tests still depend on them:

- **KITTI Stage-0 pretraining closure**: `train_KITTI_weak_nips.py`, `models/models_kitti_nips.py`, `models/bev_net.py`, `models/utils.py`, `models/cross_attention.py`, `models/swin_transformer_cross.py`, and `visualize.py`.
- **Regression-tested legacy VIGOR & DUNE files**: `train_vigor_2DoF.py`, `models/models_vigor.py`, `models/pano_utils.py`, and `models/dune.py` (inspected/tested by the CPU regression suite under `tests/`).
- **Package-level eager import**: `backbone/backbone_dino.py` (imported by `backbone/__init__.py`).

## Restoring Removed Oxford Dataset Files

The unused ~7.5 MB Oxford RobotCar dataset loader and split/yaw lookup files (`dataLoader/Oxford_dataset.py` and `dataLoader/oxford/`) were removed from the working tree because no training or evaluation entrypoint references them. They remain intact in git history and can be restored anytime with:

```bash
git checkout def2b53 -- dataLoader/Oxford_dataset.py dataLoader/oxford
```
