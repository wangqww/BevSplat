"""CPU regressions for clean-environment reproducibility and path portability."""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_FORBIDDEN_PERSONAL_PATHS = (
    "/home/qiwei",
    "/home/wangqw",
    "/data/qiwei",
    "/home/yujiao",
    "/media/yujiao",
)

_BLOCK_OPTIONAL_IMPORTS_BOOTSTRAP = """
import runpy
import sys

BLOCKED = ("plyfile", "ply_export", "open3d", "plotly")


class _BlockedImportsFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError(
                f"Blocked optional dependency in clean-env test: {fullname}",
                name=fullname,
            )
        return None


sys.meta_path.insert(0, _BlockedImportsFinder())
module_name = sys.argv[1]
sys.argv = [module_name, *sys.argv[2:]]
runpy.run_module(module_name, run_name="__main__", alter_sys=True)
"""


def _clean_env(unset_keys: tuple[str, ...], overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in unset_keys}
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(ROOT)
    )
    if overrides:
        env.update(overrides)
    return env


def _run_python(code: str, *args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", code, *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _normalize_pkg_name(req_line: str) -> str:
    base = re.split(r"[=<>!~;\s\[]", req_line.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def _parse_pyproject_dependencies(pyproject_path: Path) -> set[str]:
    text = pyproject_path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(text)
        raw_deps = data.get("project", {}).get("dependencies", [])
    else:
        match = re.search(r"(?ms)^dependencies\s*=\s*(\[.*?^\])", text)
        if not match:
            raise AssertionError("Could not locate [project].dependencies in pyproject.toml")
        raw_deps = ast.literal_eval(match.group(1))
    return {_normalize_pkg_name(dep) for dep in raw_deps if dep.strip()}


def _parse_requirements(req_path: Path) -> set[str]:
    names: set[str] = set()
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            names.add(_normalize_pkg_name(line))
    return names


class _DummyResNetBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1)


class _DummyDinoResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1)
        self.layer1 = nn.ModuleList([_DummyResNetBlock(64)])
        self.layer2 = nn.ModuleList([_DummyResNetBlock(64)])
        self.layer3 = nn.ModuleList([_DummyResNetBlock(64)])


class CleanEnvCliHelpTests(unittest.TestCase):
    def test_train_cli_help_succeeds_without_plyfile_open3d_plotly(self):
        env = _clean_env(())
        for module_name in ("kitti_main.train", "vigor_main.train"):
            with self.subTest(module=module_name):
                proc = _run_python(
                    _BLOCK_OPTIONAL_IMPORTS_BOOTSTRAP,
                    module_name,
                    "--help",
                    env=env,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{module_name} --help failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                self.assertIn("--test", proc.stdout)
                self.assertIn("--ckpt", proc.stdout)


class PortableConfigAndDataloaderTests(unittest.TestCase):
    _ENV_KEYS = (
        "KITTI_ROOT",
        "KITTI_CKPT_ROOT",
        "KITTI_NUM_WORKERS",
        "VIGOR_ROOT",
        "VIGOR_CKPT_ROOT",
        "VIGOR_NUM_WORKERS",
    )

    def test_configs_have_portable_defaults_and_honor_env_overrides(self):
        inspect_code = (
            "import json\n"
            "import kitti_main.config as kc\n"
            "import vigor_main.config as vc\n"
            "print(json.dumps({\n"
            "    'kitti_root': str(kc.KITTI_ROOT),\n"
            "    'kitti_ckpt_root': str(kc.CKPT_ROOT),\n"
            "    'kitti_stage0': str(kc.STAGE0_INIT_CKPT),\n"
            "    'kitti_save_dir': str(kc.stage1_save_dir()),\n"
            "    'vigor_root': str(vc.VIGOR_ROOT),\n"
            "    'vigor_ckpt_root': str(vc.CKPT_ROOT),\n"
            "    'vigor_save_dir': str(vc.save_dir()),\n"
            "}))\n"
        )
        default_proc = _run_python(inspect_code, env=_clean_env(self._ENV_KEYS))
        self.assertEqual(default_proc.returncode, 0, default_proc.stderr)
        defaults = json.loads(default_proc.stdout)

        self.assertEqual(Path(defaults["kitti_root"]), Path("/data/dataset/KITTI"))
        self.assertEqual(Path(defaults["vigor_root"]), Path("/data/dataset/VIGOR"))
        self.assertEqual(Path(defaults["kitti_ckpt_root"]), Path("./outputs/kitti"))
        self.assertEqual(Path(defaults["vigor_ckpt_root"]), Path("./outputs/vigor"))
        for key in ("kitti_ckpt_root", "kitti_stage0", "vigor_ckpt_root"):
            self.assertNotIn("/data/qiwei", defaults[key])
            self.assertNotIn("/home/", defaults[key])

        overrides = {
            "KITTI_ROOT": "/custom/kitti-data",
            "KITTI_CKPT_ROOT": "/custom/kitti-ckpts",
            "VIGOR_ROOT": "/custom/vigor-data",
            "VIGOR_CKPT_ROOT": "/custom/vigor-ckpts",
        }
        override_proc = _run_python(inspect_code, env=_clean_env(self._ENV_KEYS, overrides))
        self.assertEqual(override_proc.returncode, 0, override_proc.stderr)
        actual = json.loads(override_proc.stdout)

        self.assertEqual(Path(actual["kitti_root"]), Path("/custom/kitti-data"))
        self.assertEqual(Path(actual["kitti_ckpt_root"]), Path("/custom/kitti-ckpts"))
        self.assertIn(Path("/custom/kitti-ckpts"), Path(actual["kitti_save_dir"]).parents)
        self.assertEqual(Path(actual["vigor_root"]), Path("/custom/vigor-data"))
        self.assertEqual(Path(actual["vigor_ckpt_root"]), Path("/custom/vigor-ckpts"))
        self.assertIn(Path("/custom/vigor-ckpts"), Path(actual["vigor_save_dir"]).parents)

    def test_dataloaders_honor_root_and_worker_env_vars(self):
        inspect_code = (
            "import json, os\n"
            "import dataLoader.KITTI_dataset as kd\n"
            "import dataLoader.Vigor_dataset_gs as vd\n"
            "print(json.dumps({\n"
            "    'kitti_root': os.fspath(kd.root_dir),\n"
            "    'kitti_workers': kd.num_thread_workers,\n"
            "    'vigor_root': os.fspath(vd.root),\n"
            "    'vigor_workers': vd.num_thread_workers,\n"
            "}))\n"
        )
        default_proc = _run_python(inspect_code, env=_clean_env(self._ENV_KEYS))
        self.assertEqual(default_proc.returncode, 0, default_proc.stderr)
        defaults = json.loads(default_proc.stdout)

        self.assertEqual(Path(defaults["kitti_root"]), Path("/data/dataset/KITTI"))
        self.assertEqual(Path(defaults["vigor_root"]), Path("/data/dataset/VIGOR"))
        self.assertIsInstance(defaults["kitti_workers"], int)
        self.assertGreaterEqual(defaults["kitti_workers"], 1)
        self.assertLessEqual(defaults["kitti_workers"], 16)
        self.assertIsInstance(defaults["vigor_workers"], int)
        self.assertGreaterEqual(defaults["vigor_workers"], 1)
        self.assertLessEqual(defaults["vigor_workers"], 16)

        overrides = {
            "KITTI_ROOT": "/custom/kitti-loader-root",
            "KITTI_NUM_WORKERS": "3",
            "VIGOR_ROOT": "/custom/vigor-loader-root",
            "VIGOR_NUM_WORKERS": "5",
        }
        override_proc = _run_python(inspect_code, env=_clean_env(self._ENV_KEYS, overrides))
        self.assertEqual(override_proc.returncode, 0, override_proc.stderr)
        actual = json.loads(override_proc.stdout)

        self.assertEqual(Path(actual["kitti_root"]), Path("/custom/kitti-loader-root"))
        self.assertEqual(actual["kitti_workers"], 3)
        self.assertEqual(Path(actual["vigor_root"]), Path("/custom/vigor-loader-root"))
        self.assertEqual(actual["vigor_workers"], 5)


class KittiEvalFailFastTests(unittest.TestCase):
    def test_kitti_test_mode_fails_fast_when_ckpt_missing_or_nonexistent(self):
        import kitti_main.train as kitti_train

        with tempfile.TemporaryDirectory() as tmp:
            missing_ckpt = str(Path(tmp) / "nonexistent_kitti.pth")
            cases = [
                ("missing_ckpt_flag", ["--test", "1"]),
                ("empty_ckpt_flag", ["--test", "1", "--ckpt", ""]),
                ("nonexistent_ckpt_path", ["--test", "1", "--ckpt", missing_ckpt]),
            ]
            for label, argv in cases:
                with self.subTest(case=label):
                    with (
                        mock.patch.object(
                            kitti_train,
                            "BevSplatKITTI",
                            side_effect=AssertionError(
                                "BevSplatKITTI should not be built when --ckpt is invalid"
                            ),
                        ),
                        mock.patch.object(
                            kitti_train,
                            "_eval_only",
                            side_effect=AssertionError(
                                "_eval_only must never run when --ckpt is invalid"
                            ),
                        ),
                    ):
                        with self.assertRaises((FileNotFoundError, ValueError, SystemExit)) as ctx:
                            kitti_train.main(argv)
                        if isinstance(ctx.exception, SystemExit):
                            self.assertNotEqual(ctx.exception.code, 0)


class BackboneOfflineHubTests(unittest.TestCase):
    def test_kitti_backbones_honor_bevsplat_dino_repo_env_var(self):
        from backbone.backbone_dino_nips import BackboneDino
        from backbone.backbone_resnet import BackboneResnet

        def fake_hub_load(repo, model_name, **kwargs):
            if model_name == "dino_resnet50":
                return _DummyDinoResNet()
            if model_name == "dino_vitb8":
                return nn.Identity()
            raise AssertionError(f"Unexpected hub model requested: {model_name}")

        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "dino_repo"
            repo_dir.mkdir()
            (repo_dir / "hubconf.py").write_text("# local hubconf fixture\n", encoding="utf-8")
            resolved = str(repo_dir.resolve())

            with (
                mock.patch.dict(os.environ, {"BEVSPLAT_DINO_REPO": str(repo_dir)}),
                mock.patch("torch.hub.load", side_effect=fake_hub_load) as hub_mock,
            ):
                BackboneResnet()
                hub_mock.assert_called_once_with(
                    resolved,
                    "dino_resnet50",
                    trust_repo=True,
                    source="local",
                )

            with (
                mock.patch.dict(os.environ, {"BEVSPLAT_DINO_REPO": str(repo_dir)}),
                mock.patch("torch.hub.load", side_effect=fake_hub_load) as hub_mock,
            ):
                BackboneDino()
                self.assertEqual(
                    hub_mock.call_args_list,
                    [
                        mock.call(resolved, "dino_vitb8", trust_repo=True, source="local"),
                        mock.call(resolved, "dino_resnet50", trust_repo=True, source="local"),
                    ],
                )

            bad_dir = Path(tmp) / "missing_hubconf"
            bad_dir.mkdir()
            with (
                mock.patch.dict(os.environ, {"BEVSPLAT_DINO_REPO": str(bad_dir)}),
                mock.patch("torch.hub.load", side_effect=fake_hub_load) as hub_mock,
            ):
                with self.assertRaises(FileNotFoundError):
                    BackboneResnet()
                with self.assertRaises(FileNotFoundError):
                    BackboneDino()
                hub_mock.assert_not_called()


class ActiveSourceHygieneAndDepsTests(unittest.TestCase):
    def test_active_source_files_have_no_hardcoded_personal_paths(self):
        active_files: list[Path] = []
        for rel_dir in ("kitti_main", "vigor_main", "scripts", "backbone"):
            dir_path = ROOT / rel_dir
            self.assertTrue(dir_path.is_dir(), f"Expected active directory: {rel_dir}")
            active_files.extend(
                sorted(
                    p
                    for p in dir_path.iterdir()
                    if p.is_file() and p.suffix in (".py", ".sh")
                )
            )
        explicit_files = (
            "dataLoader/KITTI_dataset.py",
            "dataLoader/Vigor_dataset_gs.py",
            "models/dino_fit.py",
            "models/dune.py",
            "models/public_pretrained.py",
            "models/swin_transformer.py",
            "models/VGGW.py",
            "models/dpt_single.py",
            "gaussian/build_gaussians.py",
            "gaussian/encoder_feat_nips.py",
            "gaussian/encoder_pano.py",
            "gaussian/latent_splat_feat.py",
            "gaussian/pano_splat.py",
            "gaussian/sh_utils.py",
        )
        for rel in explicit_files:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Expected active source file: {rel}")
            active_files.append(path)

        hits: list[str] = []
        for path in active_files:
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for needle in _FORBIDDEN_PERSONAL_PATHS:
                    if needle in line:
                        hits.append(f"{rel}:{lineno}: contains {needle!r}")
        self.assertEqual(hits, [], "Hardcoded personal paths found:\n" + "\n".join(hits))

    def test_pyproject_and_requirements_declare_required_runtime_deps(self):
        pyproject_deps = _parse_pyproject_dependencies(ROOT / "pyproject.toml")
        req_deps = _parse_requirements(ROOT / "requirements-vigor.txt")
        for pkg in ("huggingface-hub", "safetensors", "tqdm"):
            with self.subTest(package=pkg):
                self.assertIn(pkg, pyproject_deps)
                self.assertIn(pkg, req_deps)


if __name__ == "__main__":
    unittest.main()
