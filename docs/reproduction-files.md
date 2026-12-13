# Files needed for reproduction

[Shared setup](../README.md#install-the-environment) · [KITTI guide](../kitti_main/README.md) · [VIGOR guide](../vigor_main/README.md)

Paths below are repository-relative unless prefixed by a dataset root. “Evaluation” means using a released localization checkpoint. “Training” additionally requires the training images/lists and initialization. Preprocessing models are only needed to create RGB/depth inputs; a localization `.pth` does not generate them.

## Prepared dataset downloads

| Dataset | Prepared data status | Download / next step |
|---|---|---|
| VIGOR | Complete preserved author corpus; all 65 compressed volumes verified against the server archive using provider MD5 and size | [Google Drive](https://drive.google.com/drive/folders/1TVEwjSp-FFWL-c6hh-bMbrKgcCvX4c8Q); restore below, then use VIGOR guide sections 3 and 4 |
| KITTI | Complete preserved author corpus; all 164 compressed volumes verified against the server archive using provider MD5 and size | [Google Drive](https://drive.google.com/drive/folders/1jYinXNmEzcUO3JBiAHtrlF9AUOtljc2v); restore KITTI below, then use KITTI guide sections 3 and 4 |

Each dataset folder is independently usable and includes its own restoration instructions and checksum manifests. Download every volume in the chosen folder and retain the metadata. Constructor assets and released localization weights remain separate downloads.

### VIGOR

The VIGOR download includes original panoramas and satellite images, historical sky-masked JPEGs and diagnostic sky-mask JPEGs, corrected lists, and both `UniK3D_same_metric/` and `UniK3D_cross_metric/`. It preserves the inputs used for the recorded VIGOR results. Using it skips VIGOR guide section 2 preprocessing and localization training; the [constructor assets](public-dependencies.md) and matching [localization weights](../vigor_main/README.md#4-download-weights-and-evaluate) are still required.

Download the complete **VIGOR** folder, retaining its `parts/` directory. It contains **65** ordered volumes, `VIGOR.tar.gz.part-0000` through `VIGOR.tar.gz.part-0064`, totaling **275792716549 bytes** (about 275.8 GB). The archive has **721992 members**, including directories. Reserve about **387 GB** for restored logical source files in addition to the downloaded parts, plus space for assets, the environment and result output. Actual allocated disk space may differ from logical file sizes.

| Downloaded file | Purpose |
|---|---|
| `parts/VIGOR.tar.gz.part-*` | All 65 segments of one gzip-compressed tar stream; a subset cannot restore the dataset |
| `SHA256SUMS` | SHA256 of every compressed volume; verify before extraction |
| `MD5SUMS` | Frozen MD5 values used to compare the uploaded volumes with the author archive |
| `volumes.tsv` | Exact concatenation order, volume sizes and modification times |
| `source.paths.txt` | Complete preserved member-name list, including directories; not per-file content hashes |
| `RESTORE_DATASETS.txt` | Standalone restoration and evaluation instructions inside the VIGOR download |
| `EXPECTED_RESULTS.json` | Unchanged six-model KITTI/VIGOR protocol, checkpoint and metric reference; this folder supplies VIGOR data, while KITTI is a separate download |
| `METADATA_SHA256SUMS` | SHA256 checks of the other six metadata files, excluding itself |

The expected SHA256 of `METADATA_SHA256SUMS` is `b8cee58c645a5d8be2ee96eb86143e3369ba60c554e34e2c93eb1fe69c2cbcea`. Use Linux with Bash, GNU coreutils, gzip and GNU tar. Choose a new data parent; the block refuses an existing `VIGOR` root and does not create an intermediate uncompressed tar file.

```bash
set -euo pipefail
export LC_ALL=C
ARCHIVE_DIR=/absolute/path/to/downloaded/VIGOR
DATA_PARENT=/absolute/path/to/new/data-parent
mkdir -p "$DATA_PARENT"
cd "$ARCHIVE_DIR"
sha256sum -c METADATA_SHA256SUMS
(cd parts && sha256sum -c ../SHA256SUMS)
test ! -e "$DATA_PARENT/VIGOR"
while IFS=$'\t' read -r PART BYTES MODTIME; do
  cat -- "parts/$PART"
done < volumes.tsv | gzip -dc | tar --acls --xattrs --no-same-owner -xpf - -C "$DATA_PARENT"
```

After restoration, set `VIGOR_ROOT` to `$DATA_PARENT/VIGOR` and continue with the [VIGOR path configuration](../vigor_main/README.md#3-configure-paths-and-dependencies) and [four-model evaluation](../vigor_main/README.md#4-download-weights-and-evaluate), including list and weight checksum checks. Keep the preserved RGB/depth inputs unchanged when comparing with `EXPECTED_RESULTS.json`. No KITTI folder or parent Drive-folder files are needed for this VIGOR download.

### KITTI

Download the complete **KITTI** folder, retaining its `parts/` directory. It contains **164** ordered volumes, `KITTI.tar.gz.part-0000` through `KITTI.tar.gz.part-0163`, totaling **701502773645 bytes** (about 701.5 GB). The archive has **1288417 members**, including directories. Reserve about **860 GB** for restored logical source files in addition to the retained compressed parts, plus space for assets, the environment and result output. Actual allocated space can differ from logical file sizes.

This preserves original RGB, historical `grd_no_sky` images, masked metric-depth PT files, satellite tiles, OXTS, date-level calibration and auxiliary files. Using it skips KITTI guide section 2 preprocessing and localization training. Preserve these historical bytes when comparing with the recorded native R10 results.

KITTI has the same archive-metadata roles as VIGOR above, with `parts/KITTI.tar.gz.part-*` and its own `SHA256SUMS`, `MD5SUMS`, `volumes.tsv`, `source.paths.txt`, `RESTORE_DATASETS.txt` and unchanged `EXPECTED_RESULTS.json`. It additionally includes `KITTI-required-input-identity.tar.gz`: an identity inventory for **152880 files / 116563396853 bytes** referenced by the fixed default loader lists. This package contains identity metadata, not those data files or full-root per-file hashes. Download it with the other metadata so the seven-line metadata checksum check succeeds; extracting or inspecting the identity package is optional and not needed for evaluation. Do not concatenate it with the archive parts.

KITTI's `METADATA_SHA256SUMS` checks the other **seven** metadata files and excludes itself. Its expected SHA256 is `4cc16cfa9061333008de6fde42119b2e3f7ed2d8b5950c749abfebfb947a4f7d`. Use Linux with Bash, GNU coreutils, gzip and GNU tar. Choose a new data parent; the block refuses an existing `KITTI` root and does not create an intermediate uncompressed tar file.

```bash
set -euo pipefail
export LC_ALL=C
ARCHIVE_DIR=/absolute/path/to/downloaded/KITTI
DATA_PARENT=/absolute/path/to/new/data-parent
mkdir -p "$DATA_PARENT"
cd "$ARCHIVE_DIR"
sha256sum -c METADATA_SHA256SUMS
(cd parts && sha256sum -c ../SHA256SUMS)
test ! -e "$DATA_PARENT/KITTI"
while IFS=$'\t' read -r PART BYTES MODTIME; do
  cat -- "parts/$PART"
done < volumes.tsv | gzip -dc | tar --acls --xattrs --no-same-owner -xpf - -C "$DATA_PARENT"
```

After restoration, the dataset root is `$DATA_PARENT/KITTI`. Return to the BevSplat code root, verify `configs/kitti-labels.sha256`, and follow [KITTI path configuration](../kitti_main/README.md#3-configure-paths-and-dependencies) and [two-model evaluation](../kitti_main/README.md#4-download-weights-and-evaluate). Export `KITTI_ROOT="$DATA_PARENT/KITTI"`, optional `KITTI_CKPT_ROOT` (default `./outputs/kitti`), `BEVSPLAT_FIT3D_REPO`, and `BEVSPLAT_DINO_REPO` — no source edits are required. Each released weight runs test1 and test2 with native `rotation_range=10`; the final weights do not need a separate Stage0 checkpoint for evaluation. No VIGOR folder or parent Drive-folder files are needed for this KITTI download.

## Shared code and initialization assets

| File or directory | Where it comes from / purpose | Needed when |
|---|---|---|
| `pyproject.toml`, `requirements-vigor.txt` | Synced localization Python dependencies (`huggingface-hub`, `safetensors`, `tqdm` included; optional `[legacy]` extra in `pyproject.toml` for `scikit-learn`/`plyfile`); measured environment in root README | Model execution; KITTI clean-machine compatibility not fully verified |
| `scripts/bootstrap_cuda.sh`, `feature_gaussian/`, `pano_feature_gaussian/` | Build feature and panorama CUDA rasterizers (includes Windows MSVC `#ifdef _WIN32` math guards and CUDA `>= 12.0` `/Zc:preprocessor` via PR #5) | KITTI uses feature; VIGOR uses panorama |
| `external/FiT3D/` | Pinned code that constructs the DINOv2/FiT3D feature extractor (`BEVSPLAT_FIT3D_REPO`) | Training and evaluation |
| `external/dino/` | Pinned DINO Torch Hub code for local overrides (`BEVSPLAT_DINO_REPO`) | KITTI and VIGOR training/evaluation via `load_hub_model` |
| `docs/public-dependencies.md` | Exact source pins, env vars (`BEVSPLAT_FIT3D_REPO`, `BEVSPLAT_DINO_REPO`, `BEVSPLAT_DUNE_REPO`), and download/hash-check commands for the five assets below | Setup |
| `configs/public-assets.json` | URL, size, full SHA256 and HF revision for initialization assets | Verify downloaded initialization bytes |
| `dino_resnet50_pretrain.pth` | DINO-pretrained ResNet50 Gaussian backbone initialization | Construction before localization checkpoint load |
| `dino_vitbase8_pretrain.pth` | DINO ViT-B/8 module initialization retained for model construction/state compatibility | Construction, even when unused by current forward |
| `dinov2_base_finetuned.pth` | FiT3D finetuned DINOv2 weights | Main feature extractor initialization |
| HF `model.safetensors` (`timm/vit_base_patch14_dinov2.lvd142m`) | timm DINOv2 base pretrained asset instantiated before FiT3D finetuned loading | Construction before localization checkpoint load |
| `vgg16-397923af.pth` | torchvision VGG16 compatibility module | Construction/state compatibility |

The four `.pth` initialization assets go under `$TORCH_HOME/hub/checkpoints/`; the safetensors asset uses the dedicated `$HF_HOME/hub` cache. A final localization checkpoint overwrites model parameters after construction, so it does not eliminate constructor downloads. Both KITTI (`backbone/backbone_dino_nips.py`, `backbone/backbone_resnet.py`) and VIGOR (`backbone/backbone_pano.py`, `backbone/backbone_pano_resnet.py`) route DINO loading through `models/public_pretrained.py:load_hub_model(..., env_var="BEVSPLAT_DINO_REPO")`; optional `models/dune.py` similarly honors `BEVSPLAT_DUNE_REPO`.

## KITTI inputs

| File/path | Purpose and required identity |
|---|---|
| `dataLoader/train_files.txt` | Bundled 19655 training frame paths; no random replacement |
| `dataLoader/test1_files.txt` | Bundled 3773 Same-Area rows: frame plus fixed shift/heading values |
| `dataLoader/test2_files.txt` | Bundled 7542 Cross-Area rows: frame plus fixed shift/heading values |
| `configs/kitti-labels.sha256` | Exact bytes of those three lists; verify from repository root |
| `$KITTI_ROOT/satmap/<date>/<drive>/<frame>.png` | Original supplied satellite tile, including its center/direction/scale; not interchangeable with arbitrary imagery |
| `$KITTI_ROOT/depth_data/<date>/<drive>/image_02/data/<frame>.png` | Original rectified left-camera RGB; also used to scale camera intrinsics |
| `$KITTI_ROOT/depth_data/<date>/calib_cam_to_cam.txt` | Date-level `P_rect_02` camera intrinsics |
| `$KITTI_ROOT/depth_data/<date>/<drive>/oxts/data/<frame>.txt` | GPS for sampling and heading for satellite alignment; required even for GPS0 |
| `image_02/grd_depth/<frame>_grd_depth.pt` | Masked metric depth, float32 `(256,1024)`, finite/nonnegative; produced by the pinned depth companion |
| `image_02/grd_no_sky/<frame>.png` | Historical masked RGB in the prepared archive, used for the recorded reference results; preserve it. The optional new CPU recipe derives a separate approximation from stored depth zeros |
| `scripts/prepare_kitti_rgb.py` | Produce depth-aligned 1024×256 PNGs from raw RGB + masked depth; refuses differing existing outputs |
| `dataLoader/KITTI_dataset.py` | Reads `KITTI_ROOT` (default `/data/dataset/KITTI`) and `KITTI_NUM_WORKERS`; frame path/perturbation parsing and input loading |
| `data_utils.py` | KITTI satellite pixel scale and camera/GPS shift conventions |
| `kitti_main/config.py` | Reads `KITTI_ROOT` and `KITTI_CKPT_ROOT` (default `./outputs/kitti`) plus model/training defaults |
| `kitti_main/{train,data,model,eval}.py` | CLI/training/fail-fast `--test 1` checkpoint loading, loader wrappers, localization model and native evaluation |
| `train_KITTI_weak_nips.py` | Optional legacy Stage0 entry (requires `scikit-learn`, e.g. `uv sync --extra legacy`); edit its explicit GPU/output paths before pretraining |
| Stage0 `model_4.pth` | Complete Stage0 model state used to initialize compatible Stage1 keys, not just a rotation-head file; training-only requirement |
| `KITTI_no_GPS.pth`, `KITTI_GPS.pth` | Released final localization models in the OneDrive parent; each tests both test1/test2. Full SHA256, exact 989-key loading and native 10° evaluation results are verified |
| `configs/kitti-checkpoints.sha256` | Verify the exact two downloaded KITTI localization weight files |
| `configs/reproduction-reference.json` | KITTI R10 and current VIGOR protocol settings, checkpoint identities, split sizes and full-precision reference metrics |

`grd_height/` is an auxiliary depth-companion output; the main KITTI localization loader does not require it. Stage0 uses the same prepared dataset, so it does not bypass RGB/depth preparation.

## VIGOR inputs

| File/path | Purpose and required identity |
|---|---|
| `$VIGOR_ROOT/splits__corrected/<city>/satellite_list.txt` | Satellite filename index/order |
| `same_area_balanced_train__corrected.txt` | Same-Area source training pair/offset list; ordered 80%/20% train/validation |
| `same_area_balanced_test__corrected.txt` | Same-Area official test pair/offset list |
| `pano_label_balanced__corrected.txt` | Cross-Area list; city choice separates train/validation from official test |
| `configs/vigor-labels.sha256` | 16 exact list identities across four cities; does not verify images or depth; corrected texts are not bundled |
| SliceMatch `VIGOR_corrected_labels/splits__corrected/` | [Pinned corrected-label source](https://github.com/tudelft-iv/SliceMatch/tree/73d27e95e4e808f8259a7e3a7bbf9944afbbc948/VIGOR_corrected_labels), commit `73d27e95e4e808f8259a7e3a7bbf9944afbbc948`; all 16 upstream files SHA256-verified against our manifest; no SliceMatch model weights/code required for localization |
| `$VIGOR_ROOT/<city>/satellite/*.jpg` | Target satellite images referenced by list indices |
| `$VIGOR_ROOT/<city>/panorama/*.jpg` | Original panorama; loader opens it even where the current forward does not use that branch |
| `$VIGOR_ROOT/<city>/pano_mask_sky/*.jpg` | Masked panorama used by the Gaussian encoder and UniK3D preprocessing |
| `$VIGOR_ROOT/<city>/sky_mask/*` | Optional diagnostic masks (historical JPEG or generated PNG); not consumed by localization |
| `$VIGOR_ROOT/<city>/UniK3D_same_metric/*_depth.npy` | Same-Area metric depth, float32 `(1,320,640)` |
| `$VIGOR_ROOT/<city>/UniK3D_cross_metric/*_depth.npy` | Cross-Area metric depth; keep its protocol identity |
| `scripts/prepare_vigor_depth.py` | Portable bridge selecting corrected lists/order and producing the required metric-depth layout |
| `dataLoader/Vigor_dataset_gs.py` | Reads `VIGOR_ROOT` (default `/data/dataset/VIGOR`) and `VIGOR_NUM_WORKERS` (safe CPU-bounded default `<= 16`), city/list order, input parsing and ordered split |
| `vigor_main/config.py` | Reads `VIGOR_ROOT` and `VIGOR_CKPT_ROOT` (default `./outputs/vigor`) plus compatibility defaults; explicit current CLI settings override them |
| `vigor_main/{train,data,model,eval}.py` | CLI/strict checkpoint loading/training, split wrappers, behavior selection, native evaluation |
| `VIGOR_same_GPS0_corrected_E2_model14.pth` | Fixed final current Same-Area model without GPS loss |
| `VIGOR_same_GPS1_corrected_E2_model14.pth` | Fixed final current Same-Area model with GPS loss |
| `VIGOR_cross_GPS0_corrected_E2_model14.pth` | Fixed final current Cross-Area model without GPS loss |
| `VIGOR_cross_GPS1_corrected_E2_model14.pth` | Fixed final current Cross-Area model with GPS loss |
| `checkpoints/corrected-e2-manifest.json` | Maps the four names to area/GPS/recipe and full model SHA256 |
| `checkpoints/SHA256SUMS` | Verify the four downloaded localization checkpoint bytes in their download directory |

All four VIGOR files are in OneDrive `corrected-e2-fresh15-20261027`; KITTI/paper files are in its parent. Neither `model_14.pth` alone nor its SHA encodes runtime corrected/crop behavior. The VIGOR guide defines an independent evaluation block with all settings explicit.

## Preprocessing assets

Use compatible **separate preprocessing environments**. Localization backbone weights above are not replacements for these models.

| Code/model | Dataset and purpose | Exact identity/source |
|---|---|---|
| `external/Depth-Anything-V2/` | KITTI depth and VIGOR sky masking companion | commit `25ed77cad6983520960bde74ace90e65c6a8db41` |
| `metric_depth/mask_vigor_sky.py` | VIGOR V1 raw exact-zero sky rule; outputs masked JPEG + auxiliary PNG | Pinned companion above |
| `metric_depth/predict_KITTI_depth.py` | KITTI V1 `>0.05` mask × V2 metric depth; no RGB output | Pinned companion above; edit documented paths |
| `metric_depth/checkpoints/depth_anything_vitl14.pth` | Depth Anything **V1 ViT-L** sky model for both datasets | Upstream `LiheYoung/depth_anything_vitl14/pytorch_model.bin`, renamed locally; SHA256 `6c6a383e33e51c5fdfbf31e7ebcda943973a9e6a1cbef1564afe58d7f2e8fe63` |
| `metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vitl.pth` | Depth Anything **V2 Metric VKITTI Large**, KITTI metric depth (not VIGOR depth) | HF revision `070e97e4b80e317ec1d03c19927304f4091a180b`; 1341401064 bytes; provider LFS SHA256 `239b1054a369e66da2576e9a118d6d7c12d90dc8ebe609579a9a09cd8e05fe38` |
| `external/UniK3Dnew/` | VIGOR spherical metric-depth implementation | commit `83f63a31332e6998dabb2619a7c5b8358d17712a` |
| HF `lpiccinelli/unik3d-vitl` snapshot | VIGOR metric-depth model/config; keep full snapshot/cache, not just an arbitrarily renamed tensor | revision `008aa54308b8bc142f74c9c7b098833aaede06bd`; [download command](data-preparation.md#metric-depth) |

From the pinned Depth Anything companion root, these downloads create the exact local filenames expected above:

```bash
mkdir -p metric_depth/checkpoints
curl -fL https://huggingface.co/LiheYoung/depth_anything_vitl14/resolve/main/pytorch_model.bin \
  -o metric_depth/checkpoints/depth_anything_vitl14.pth
curl -fL https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/resolve/070e97e4b80e317ec1d03c19927304f4091a180b/depth_anything_v2_metric_vkitti_vitl.pth \
  -o metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vitl.pth
echo "6c6a383e33e51c5fdfbf31e7ebcda943973a9e6a1cbef1564afe58d7f2e8fe63  metric_depth/checkpoints/depth_anything_vitl14.pth" | sha256sum -c -
echo "239b1054a369e66da2576e9a118d6d7c12d90dc8ebe609579a9a09cd8e05fe38  metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vitl.pth" | sha256sum -c -
```

The V2 identity above comes from pinned public Hugging Face LFS metadata. It verifies that download, not the byte identity of the author's historical KITTI depth generator. VIGOR does not need the V2 metric weight. Read each dataset guide before running the companion: its mask rules and output formats differ.

## Tests, CI, and archived legacy files

| Path | Purpose |
|---|---|
| `tests/test_kitti_rgb.py`, `tests/test_vigor_*.py` | CPU regression tests for KITTI RGB helper and VIGOR E2 model/data/training behavior |
| `tests/test_legacy_kitti_and_dune.py` | Regression tests for `TransOptimizerG2SP_V1` level-0 dispatch and portable `BEVSPLAT_DUNE_REPO` hub loading (PR #6) |
| `tests/test_windows_portability.py` | Regression tests for `_WIN32` CUDA math guards, CUDA `>= 12.0` MSVC preprocessor flags, and case-insensitive filename safety (PR #5) |
| `tests/test_repro_portability.py` | Clean-env portability tests: `--help` without optional viz/ply deps, `KITTI_*`/`VIGOR_*` env defaults & overrides, fail-fast KITTI `--test 1`, `BEVSPLAT_DINO_REPO` parity, zero personal paths in active code, and dependency sync |
| `.github/workflows/ci.yml` | GitHub Actions CPU CI workflow running `pytest`, `ruff`, CLI `--help` smoke tests, and `configs/kitti-labels.sha256` verification |
| [legacy/README.md](../legacy/README.md) (`legacy/{kitti_seq,kitti_weather,baselines,unused}/`) | 26 archived unreferenced historical experiment scripts and helper modules; outside the official reproduction recipes |
| `train_KITTI_weak_nips.py`, `train_vigor_2DoF.py`, `models/models_vigor.py`, `models/dune.py` | Coupled historical files retained in place for optional KITTI Stage-0 pretraining, existing regression tests, and optional DUNE hub loading |

Unused clutter artifacts (editor configs, log/debug images, unused copy files) and the unused 7.5 MB Oxford dataset files (`dataLoader/Oxford_dataset.py` and `dataLoader/oxford/`) were removed from the active tree; Oxford files can be restored from git history via `git checkout def2b53 -- dataLoader/Oxford_dataset.py dataLoader/oxford`.

## Result files and reproducibility evidence

| File | Meaning |
|---|---|
| KITTI `test{1,2}_result.mat` / `test{1,2}_results.txt` | Your input's predictions/GT and native metrics for each test area |
| VIGOR `<area>_val_result.mat` / `<area>_val_results.txt` | Internal validation predictions/GT and metrics |
| VIGOR `<area>_result.mat` / `<area>_results.txt` | Official test predictions/GT and metrics |
| Saved `model_<index>.pth` | Model-only state; current VIGOR final index 14 means epoch 15, KITTI Stage1 final index 9 means epoch 10 |

These outputs are created by evaluation/training; they are not required downloads. Model-only files do not restore full optimizer/RNG state for exact training recovery. Preserve the code revision, complete CLI/env settings, source-list identities and generated-input identities with each result. List/asset/model hashes cover their declared files. The prepared KITTI and VIGOR downloads additionally bind every compressed volume of each complete preserved corpus; verify the chosen folder's metadata and archive checksums before restoration. This does not establish a clean-machine installation, bitwise raw-data regeneration or training-from-scratch reproduction.
