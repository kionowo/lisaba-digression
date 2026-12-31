"""scripts/check_distributions.py refuses what PyPI would make permanent.

A release that passes it, and one planted case per check: each fault is
reported, and reported for what it is.
"""

from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_distributions import check  # noqa: E402

V = "0.1.0"
PLATFORMS = ("manylinux_2_17_x86_64.manylinux2014_x86_64", "win_amd64", "macosx_10_12_universal2")


def wheel(dist: Path, platform: str, *, version: str = V, python: str = "cp312", abi: str = "abi3",
          extension: bool = True, licences=("LICENSE", "NOTICE"),
          licence_expression: str | None = "Apache-2.0") -> Path:
    path = dist / f"lisaba_digression-{version}-{python}-{abi}-{platform}.whl"
    info = f"lisaba_digression-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("lisaba_digression/__init__.py", "")
        if extension:
            suffix = "pyd" if platform.startswith("win") else "so"
            z.writestr(f"lisaba_digression/lisaba_digression.abi3.{suffix}", b"\0")
        for licence in licences:
            z.writestr(f"{info}/licenses/{licence}", "text")
        metadata = "Metadata-Version: 2.4\nName: lisaba-digression\n"
        if licence_expression:
            metadata += f"License-Expression: {licence_expression}\n"
        z.writestr(f"{info}/METADATA", metadata)
    return path


def sdist(dist: Path, *, version: str = V, leave_out: str | None = None) -> Path:
    path = dist / f"lisaba_digression-{version}.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        for name in ("LICENSE", "NOTICE", "pyproject.toml", "rust/core/src/lib.rs", "rust/python/src/lib.rs"):
            if name == leave_out:
                continue
            data = b"x"
            member = tarfile.TarInfo(f"lisaba_digression-{version}/{name}")
            member.size = len(data)
            t.addfile(member, io.BytesIO(data))
    return path


@pytest.fixture
def release(tmp_path: Path) -> Path:
    for platform in PLATFORMS:
        wheel(tmp_path, platform)
    sdist(tmp_path)
    return tmp_path


def test_a_complete_release_passes(release: Path):
    assert check(release, V) == []


def only(problems: list[str], fragment: str) -> None:
    assert len(problems) == 1 and fragment in problems[0], problems


def test_a_missing_platform_is_named(release: Path):
    next(release.glob("*win_amd64.whl")).unlink()
    only(check(release, V), "no wheel for Windows")


def test_a_plain_linux_wheel_is_refused(release: Path):
    next(release.glob("*manylinux*.whl")).unlink()
    wheel(release, "linux_x86_64")
    problems = check(release, V)
    assert any("no wheel for Linux" in p for p in problems), problems
    assert any("linux_x86_64" in p and "refuses" in p for p in problems), problems


def test_a_wheel_of_another_version_is_refused(tmp_path: Path):
    for platform in PLATFORMS[:2]:
        wheel(tmp_path, platform)
    wheel(tmp_path, PLATFORMS[2], version="0.2.0")
    sdist(tmp_path)
    only(check(tmp_path, V), "version 0.2.0, the manifests say 0.1.0")


def test_a_wheel_for_another_python_is_refused(tmp_path: Path):
    wheel(tmp_path, PLATFORMS[0], python="cp313")
    for platform in PLATFORMS[1:]:
        wheel(tmp_path, platform)
    sdist(tmp_path)
    only(check(tmp_path, V), "built for cp313-abi3")


def test_a_wheel_without_the_extension_is_refused(tmp_path: Path):
    wheel(tmp_path, PLATFORMS[0], extension=False)
    for platform in PLATFORMS[1:]:
        wheel(tmp_path, platform)
    sdist(tmp_path)
    only(check(tmp_path, V), "no compiled extension")


def test_a_wheel_without_the_notice_is_refused(tmp_path: Path):
    wheel(tmp_path, PLATFORMS[0], licences=("LICENSE",))
    for platform in PLATFORMS[1:]:
        wheel(tmp_path, platform)
    sdist(tmp_path)
    only(check(tmp_path, V), "licenses/NOTICE is missing")


def test_a_wheel_without_the_licence_expression_is_refused(tmp_path: Path):
    wheel(tmp_path, PLATFORMS[0], licence_expression=None)
    for platform in PLATFORMS[1:]:
        wheel(tmp_path, platform)
    sdist(tmp_path)
    only(check(tmp_path, V), "License-Expression")


def test_an_sdist_without_the_rust_core_is_refused(tmp_path: Path):
    for platform in PLATFORMS:
        wheel(tmp_path, platform)
    sdist(tmp_path, leave_out="rust/core/src/lib.rs")
    only(check(tmp_path, V), "rust/core/src/lib.rs is missing")


def test_no_sdist_is_refused(tmp_path: Path):
    for platform in PLATFORMS:
        wheel(tmp_path, platform)
    only(check(tmp_path, V), "0 source distributions")
