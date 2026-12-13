"""CPU portability checks for Windows/macOS builds and case-insensitive filesystems."""
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import setuptools
import torch
import torch.utils.cpp_extension as cpp_ext

ROOT = Path(__file__).resolve().parents[1]
_SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "build", "dist"}


def _extract_win32_guarded_lines(text: str) -> tuple[bool, bool, list[str], list[str], list[str]]:
    """Return (saw_win32, closed_win32, win32_lines, outside_lines, unclosed_stack)."""
    stack: list[str] = []
    saw_win32 = False
    closed_win32 = False
    win32_lines: list[str] = []
    outside_lines: list[str] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if re.match(r"^#\s*ifdef\s+_WIN32\b", stripped) or re.match(
            r"^#\s*if\s+defined\s*\(\s*_WIN32\s*\)", stripped
        ):
            stack.append("_WIN32")
            saw_win32 = True
            continue
        if re.match(r"^#\s*(?:if|ifdef|ifndef)\b", stripped):
            stack.append("other")
            continue
        if re.match(r"^#\s*else\b", stripped):
            if stack and stack[-1] == "_WIN32":
                stack[-1] = "not_WIN32"
            continue
        if re.match(r"^#\s*endif\b", stripped):
            if stack:
                popped = stack.pop()
                if popped in ("_WIN32", "not_WIN32"):
                    closed_win32 = True
            continue
        if "_WIN32" in stack:
            win32_lines.append(stripped)
        else:
            outside_lines.append(stripped)

    return saw_win32, closed_win32, win32_lines, outside_lines, stack


class WindowsPortabilityTests(unittest.TestCase):
    def test_no_case_colliding_source_paths(self):
        if (ROOT / ".git").exists() and shutil.which("git"):
            out = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True)
            tracked_paths = [line.strip() for line in out.splitlines() if line.strip()]
        else:
            tracked_paths = [
                p.relative_to(ROOT).as_posix()
                for p in ROOT.rglob("*")
                if p.is_file() and not (_SKIP_DIRS & set(p.relative_to(ROOT).parts))
            ]
        seen: dict[str, str] = {}
        collisions: list[tuple[str, str]] = []
        for p in tracked_paths:
            folded = p.casefold()
            if folded in seen and seen[folded] != p:
                collisions.append((seen[folded], p))
            seen[folded] = p
        self.assertEqual(collisions, [])
        self.assertIn("models/dino_fit.py", tracked_paths)
        self.assertNotIn("models/dino_Fit.py", tracked_paths)
        self.assertTrue((ROOT / "models" / "dino_fit.py").is_file())

    def test_cuda_auxiliary_headers_guard_win32_math_constants(self):
        for rel in (
            "feature_gaussian/cuda_rasterizer/auxiliary.h",
            "pano_feature_gaussian/cuda_rasterizer/auxiliary.h",
        ):
            with self.subTest(header=rel):
                text = (ROOT / rel).read_text(encoding="utf-8")
                saw_win32, closed_win32, win32_lines, outside_lines, unclosed = (
                    _extract_win32_guarded_lines(text)
                )
                self.assertTrue(saw_win32, f"{rel} must contain an #ifdef _WIN32 guard")
                self.assertTrue(closed_win32, f"{rel} #ifdef _WIN32 block must be closed")
                self.assertEqual(unclosed, [], f"{rel} has unbalanced preprocessor directives")
                win32_block = "\n".join(win32_lines)
                outside_block = "\n".join(outside_lines)
                for token in (
                    "#define _USE_MATH_DEFINES",
                    "#define M_PI ",
                    "#define M_1_PI ",
                    "#define M_1_PIf32 ",
                ):
                    self.assertIn(token, win32_block)
                    self.assertNotIn(token, outside_block)

    def test_setup_nvcc_flags_add_msvc_preprocessor_only_on_win32_cuda_12_plus(self):
        cases = [
            ("posix", "12.4", False),
            ("nt", "11.8", False),
            ("nt", "12.0", True),
            ("nt", "12.8", True),
            ("nt", None, False),
        ]
        for rel in ("feature_gaussian/setup.py", "pano_feature_gaussian/setup.py"):
            setup_path = ROOT / rel
            code = compile(setup_path.read_text(encoding="utf-8"), str(setup_path), "exec")
            for os_name, cuda_ver, expect_msvc_flag in cases:
                with self.subTest(setup=rel, os_name=os_name, cuda=cuda_ver):
                    captured_exts: list[dict] = []

                    def fake_cuda_extension(*args, **kwargs):
                        captured_exts.append(kwargs)
                        return kwargs

                    def fake_setup(**kwargs):
                        return kwargs

                    with (
                        mock.patch.object(setuptools, "setup", fake_setup),
                        mock.patch.object(cpp_ext, "CUDAExtension", fake_cuda_extension),
                        mock.patch.object(cpp_ext, "BuildExtension", object),
                        mock.patch.object(torch.version, "cuda", cuda_ver),
                        mock.patch.object(os, "name", os_name),
                    ):
                        exec(code, {"__file__": str(setup_path), "__name__": "__main__"})

                    self.assertEqual(len(captured_exts), 1)
                    nvcc_flags = captured_exts[0]["extra_compile_args"]["nvcc"]
                    self.assertTrue(
                        any(f.startswith("-I") and "third_party/glm" in f for f in nvcc_flags)
                    )
                    if expect_msvc_flag:
                        self.assertIn("-Xcompiler", nvcc_flags)
                        idx = nvcc_flags.index("-Xcompiler")
                        self.assertEqual(
                            nvcc_flags[idx : idx + 2], ["-Xcompiler", "/Zc:preprocessor"]
                        )
                    else:
                        self.assertNotIn("-Xcompiler", nvcc_flags)
                        self.assertNotIn("/Zc:preprocessor", nvcc_flags)


if __name__ == "__main__":
    unittest.main()
