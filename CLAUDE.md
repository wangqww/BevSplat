# Repository development notes

The supported release workflows for both **KITTI** (`kitti_main/`) and **VIGOR** (`vigor_main/`) are documented in `README.md`, `kitti_main/README.md`, `vigor_main/README.md`, and `docs/`. Current VIGOR E2 explicitly selects `--model_behavior corrected --translation_origin crop`; compatibility CLI defaults differ. Do not infer runtime settings from a checkpoint filename or state dictionary.

## Active official workflows

- **KITTI (3-DoF Stage-1)**:
  - Entry/optimizer/schedule/config: `kitti_main/train.py`, `kitti_main/config.py`; model: `kitti_main/model.py`; loss: `kitti_main/losses.py`; eval: `kitti_main/eval.py`.
  - Dataset & loader wrappers: `kitti_main/data.py`, `dataLoader/KITTI_dataset.py`, `data_utils.py`.
  - Gaussian encoder & renderer: `gaussian/encoder_feat_nips.py`, `vis_gaussian_feat.py`, `feature_gaussian/` (`feat_gaussian`).
  - Preprocessing helper: `scripts/prepare_kitti_rgb.py`.
  - Fail-fast eval: `kitti_main/train.py --test 1` rejects missing or nonexistent `--ckpt`.
- **VIGOR (2-DoF corrected/crop E2)**:
  - Entry/optimizer/schedule/config: `vigor_main/train.py`, `vigor_main/config.py`; model: `vigor_main/model.py`; loss/correlation: `vigor_main/losses.py`; native metrics/MAT: `vigor_main/eval.py`.
  - Ordered data splits: `vigor_main/data.py`, `dataLoader/Vigor_dataset_gs.py`.
  - Gaussian encoder & renderer: `gaussian/encoder_pano.py`, `vis_gaussian_pano.py`, `pano_feature_gaussian/` (`pano_gaussian_feat`).
  - Portable pinned preprocessing bridge: `scripts/prepare_vigor_depth.py`.
- **Shared backbones & portable environment overrides (no source edits)**:
  - Hub/cache overrides: `models/public_pretrained.py`, `models/dino_fit.py` (`BEVSPLAT_FIT3D_REPO`), `backbone/backbone_{dino_nips,resnet,pano,pano_resnet}.py` (`BEVSPLAT_DINO_REPO`), `models/dune.py` (`BEVSPLAT_DUNE_REPO`).
  - Dataset/output/worker env vars: `KITTI_ROOT`, `KITTI_CKPT_ROOT` (default `./outputs/kitti`), `KITTI_NUM_WORKERS`, `VIGOR_ROOT`, `VIGOR_CKPT_ROOT` (default `./outputs/vigor`), `VIGOR_NUM_WORKERS` (safe CPU-bounded default `<= 16`).
  - Dependencies: `pyproject.toml` and `requirements-vigor.txt` are synced (`huggingface-hub`, `safetensors`, `tqdm` included); optional `pyproject.toml` `[legacy]` extra covers `scikit-learn`/`plyfile`.
- **Tests & CI**:
  - Public CPU regressions live in `tests/` (`test_vigor_*.py`, `test_kitti_rgb.py`, `test_legacy_kitti_and_dune.py`, `test_windows_portability.py`, `test_repro_portability.py`); GPU/private-controller tests skip cleanly on CPU.
  - Automated CPU CI runs in `.github/workflows/ci.yml` (tests, lint, `--help` smoke, KITTI split SHA256 verification).

## Legacy and archived files

- Unreferenced historical experiments (`kitti_seq/`, `kitti_weather/`, `baselines/`, `unused/`) are archived under `legacy/` (see `legacy/README.md`). Unused Oxford dataset files were removed and remain recoverable via `git checkout def2b53 -- dataLoader/Oxford_dataset.py dataLoader/oxford`.
- Coupled legacy files kept in place: `train_KITTI_weak_nips.py` (optional KITTI Stage-0 rotation pretraining; requires `scikit-learn`), `train_vigor_2DoF.py` and `models/models_vigor.py` (inspected by existing regression tests), and `models/dune.py` (portable DUNE hub loader).

## Guardrails

Preserve scientific objective, labels, split order, decoder origin, `nn.Module` checkpoint state-dict key names, and native float32 strict-threshold metrics when making packaging or portability changes. Model-only snapshots are not exact optimizer/RNG resume checkpoints. Do not claim paper-table reproduction from current corrected E2 VIGOR results. Retain third-party rasterizer licenses (`feature_gaussian/LICENSE.md`, `pano_feature_gaussian/LICENSE.md`).
