#!/usr/bin/env python3
"""What the release would upload to PyPI, checked before it is uploaded.

A version on PyPI is permanent: a file uploaded under it can be deleted, never
replaced. So everything that would make a release wrong is checked on the files
themselves, in the dry run as in the real one:

* one sdist, and a wheel for each platform the release promises — Linux
  (manylinux: PyPI refuses a plain `linux_x86_64` wheel), Windows and macOS
  (universal2, so Intel Macs are not left to build from source);
* every file named with the version the manifests carry (check_versions.py);
* every wheel built for the stable ABI of CPython 3.12 (`cp312-abi3`), which every
  later Python loads, and carrying the compiled extension: a wheel of the Python files alone
  installs and then fails at import;
* the licence and the notice in every file, and the licence declared as an
  SPDX expression in the metadata.

    python3 scripts/check_distributions.py dist
"""

from __future__ import annotations

import pathlib
import re
import sys
import tarfile
import zipfile

from check_versions import version_in

NAME = "lisaba_digression"

#: The platforms a release promises, by the tag their wheel must carry.
PLATFORMS = {
    "Linux (manylinux)": re.compile(r"manylinux[_\w]*_x86_64"),
    "Windows": re.compile(r"win_amd64"),
    "macOS (universal2)": re.compile(r"macosx_[\d_]+_universal2"),
}


def metadata_field(text: str, field: str) -> str | None:
    found = re.search(rf"^{field}: (.+)$", text, re.MULTILINE)
    return found.group(1).strip() if found else None


def check_wheel(wheel: pathlib.Path, version: str) -> list[str]:
    problems: list[str] = []
    parts = wheel.name[: -len(".whl")].split("-")
    if len(parts) != 5:
        return [f"{wheel.name}: not a wheel file name (name-version-python-abi-platform)"]
    _name, wheel_version, python, abi, _platform = parts
    if wheel_version != version:
        problems.append(f"{wheel.name}: version {wheel_version}, the manifests say {version}")
    if (python, abi) != ("cp312", "abi3"):
        problems.append(f"{wheel.name}: built for {python}-{abi}, not cp312-abi3")

    names = zipfile.ZipFile(wheel).namelist()
    if not any(re.fullmatch(rf"{NAME}/{NAME}\.[^/]*(so|pyd)", n) for n in names):
        problems.append(f"{wheel.name}: no compiled extension ({NAME}/{NAME}.*.so or .pyd)")
    dist_info = f"{NAME}-{wheel_version}.dist-info"
    for licence in ("LICENSE", "NOTICE"):
        if f"{dist_info}/licenses/{licence}" not in names:
            problems.append(f"{wheel.name}: {dist_info}/licenses/{licence} is missing")
    if f"{dist_info}/METADATA" in names:
        metadata = zipfile.ZipFile(wheel).read(f"{dist_info}/METADATA").decode("utf-8")
        if metadata_field(metadata, "License-Expression") != "Apache-2.0":
            problems.append(f"{wheel.name}: METADATA does not declare License-Expression: Apache-2.0")
    else:
        problems.append(f"{wheel.name}: {dist_info}/METADATA is missing")
    return problems


def check_sdist(sdist: pathlib.Path, version: str) -> list[str]:
    expected = f"{NAME}-{version}.tar.gz"
    if sdist.name != expected:
        return [f"{sdist.name}: expected {expected}"]
    root = f"{NAME}-{version}"
    names = set(tarfile.open(sdist).getnames())
    needed = ["LICENSE", "NOTICE", "pyproject.toml", "rust/core/src/lib.rs", "rust/python/src/lib.rs"]
    return [f"{sdist.name}: {path} is missing" for path in needed if f"{root}/{path}" not in names]


def check(dist: pathlib.Path, version: str) -> list[str]:
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    problems: list[str] = []
    if len(sdists) != 1:
        problems.append(f"{len(sdists)} source distributions in {dist}, expected 1")
    for platform, tag in PLATFORMS.items():
        if not any(tag.search(w.name) for w in wheels):
            problems.append(f"no wheel for {platform}")
    for wheel in wheels:
        if not any(tag.search(wheel.name) for tag in PLATFORMS.values()):
            problems.append(f"{wheel.name}: a platform tag PyPI refuses or the release does not promise")
        problems += check_wheel(wheel, version)
    for sdist in sdists:
        problems += check_sdist(sdist, version)
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    version = version_in(pathlib.Path("pyproject.toml"), "project")
    if version is None:
        print("✗ pyproject.toml has no [project] version")
        return 1
    problems = check(pathlib.Path(argv[1]), version)
    for problem in problems:
        print(f"✗ {problem}")
    if problems:
        return 1
    print(f"✓ {argv[1]}: one sdist and a wheel per platform, all {version}, each with its licence")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
