#!/usr/bin/env python3
"""One version, in four places, and they must agree.

`pyproject.toml`, `rust/core/Cargo.toml` and `rust/python/Cargo.toml` each carry
a version, and a release is cut by pushing a `vX.Y.Z` tag. Nothing compared any
of them. A tag `v0.2.0` pushed against manifests still saying `0.1.0` published
a wheel named `0.1.0` under a release called `0.2.0` — and the next person
installing `0.2.0` got whatever `0.1.0` was, or nothing.

Two ways to run it:

* `python3 scripts/check_versions.py` — the manifests must agree with each
  other. This runs in ordinary CI, so drift is found before a tag exists.
* `python3 scripts/check_versions.py v0.2.0` — they must also equal the tag.
  This runs first in the release workflow, before anything is built.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: (path, the section the version must come from). The section matters:
#: `[project] version` is the package's, and a `version` under
#: `[tool.something]` is not.
SOURCES = [
    (pathlib.Path("pyproject.toml"), "project"),
    (pathlib.Path("rust/core/Cargo.toml"), "package"),
    (pathlib.Path("rust/python/Cargo.toml"), "package"),
]


def version_in(path: pathlib.Path, section: str) -> str | None:
    """The `version` of `[section]` in a TOML file, without a TOML parser.

    Read by hand because this runs before dependencies are installed, on a
    runner that has only what the workflow set up.
    """
    text = (ROOT / path).read_text(encoding="utf-8")
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped == f"[{section}]"
            continue
        if not in_section:
            continue
        found = re.match(r'version\s*=\s*"([^"]+)"', stripped)
        if found:
            return found.group(1)
    return None


def main(argv: list[str]) -> int:
    tag = argv[1] if len(argv) > 1 else None

    found: dict[str, str | None] = {}
    missing: list[str] = []
    for path, section in SOURCES:
        if not (ROOT / path).is_file():
            missing.append(f"{path} does not exist")
            continue
        value = version_in(path, section)
        if value is None:
            missing.append(f"{path} has no version under [{section}]")
            continue
        found[str(path)] = value

    if missing:
        for problem in missing:
            print(f"✗ {problem}")
        return 1

    distinct = set(found.values())
    if len(distinct) != 1:
        print("✗ the manifests disagree about the version:")
        for path, value in found.items():
            print(f"    {path}: {value}")
        print("  A release built from these would ship a wheel and a crate")
        print("  carrying different numbers.")
        return 1

    version = distinct.pop()

    if tag is None:
        print(f"✓ every manifest says {version}")
        return 0

    expected = tag[1:] if tag.startswith("v") else tag
    if expected != version:
        print(f"✗ the tag is {tag} and every manifest says {version}.")
        print("  Publishing would name the release after the tag and the")
        print("  artefacts after the manifests, and whoever installs the")
        print("  released version would not get what the tag points at.")
        print(f"  Set the version to {expected} in:")
        for path, _section in SOURCES:
            print(f"    {path}")
        return 1

    print(f"✓ the tag {tag} and every manifest agree on {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
