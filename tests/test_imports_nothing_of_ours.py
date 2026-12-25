"""lisaba-digression imports and declares nothing of ours but itself.

It is a base: at the bottom of the chain (Lisaba's docs/DISTRIBUTIONS.md
and the split plan), so a consumer that installs it gets nothing else of
ours. It never imports or declares a product — `lisaba`, an engine such as
`kumbukumbu_asmis` or `kumbukumbu_rag`, a gateway such as `kumbukumbu_saas`,
an application — nor another base.

Found, not listed: every Python file of the repository is parsed, so an
import inside a function, a `try:` or an `if TYPE_CHECKING:` counts, and so
does a string handed to `importlib.import_module`, `__import__` or
`pytest.importorskip`. The dependencies come from pyproject.toml, which must
state them statically: metadata a backend computes (`project.dynamic`) cannot
be read here, and could declare anything. A base imported by the shipped code
must be a runtime dependency, or in the extra of the feature that imports it
— never only in a development extra, which a user's install does not have.
Planted cases show every check reports what it is for.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest


def _root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("no pyproject.toml above this test")


ROOT = _root()

#: Import names of ours: any module starting with one of these.
OURS = ("lisaba", "kumbukumbu", "sawabona", "jagora", "nazelo", "pimatika", "litatoli",
        "talasala", "muundo", "kionowo", "sidekick")

#: This repository's own import names -> its distribution.
OWN = {'lisaba_digression': 'lisaba-digression'}

#: Bases it may import, each only if pyproject.toml declares its distribution.
BASES = {}

#: Extras for working on the repository, not for running what it ships.
DEVELOPMENT_EXTRAS = {"dev", "develop", "development", "test", "tests", "testing", "docs", "doc",
                      "lint", "typing"}

_SKIP = {".git", ".venv", ".venv_posix", "venv", "node_modules", "target", "build", "dist",
         "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}

_IMPORTERS = {"import_module", "__import__", "importorskip"}


def imported(source: str) -> list[tuple[int, str]]:
    """(line, top-level module) for every absolute import and import string."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in _IMPORTERS:
                found.append((node.lineno, node.args[0].value.split(".")[0]))
    return found


def forbidden_imports(source: str) -> list[tuple[int, str]]:
    return [(line, name) for line, name in imported(source)
            if name.startswith(OURS) and name not in OWN and name not in BASES]


def _python_files(*roots: Path):
    for root in roots or (ROOT,):
        for path in sorted(root.rglob("*.py")):
            if not _SKIP & set(path.relative_to(ROOT).parts):
                yield path


def _distribution(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[@(]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def static_problems(pyproject_text: str) -> list[str]:
    """What keeps the declared dependencies from being read here."""
    data = tomllib.loads(pyproject_text)
    if "project" not in data:
        return ["no [project] table: the dependencies would come from the build backend, unread"]
    dynamic = set(data["project"].get("dynamic", []))
    return [f"{field} is dynamic: computed by the build backend, unread here"
            for field in ("dependencies", "optional-dependencies") if field in dynamic]


def declarations(pyproject_text: str) -> dict[str, set[str]]:
    """Distribution names by section: "" for the runtime dependencies, then
    each extra by name."""
    project = tomllib.loads(pyproject_text).get("project", {})
    found = {"": {_distribution(r) for r in project.get("dependencies", [])}}
    for extra, requirements in project.get("optional-dependencies", {}).items():
        found[extra] = {_distribution(r) for r in requirements}
    return found


def declared(pyproject_text: str) -> set[str]:
    return set().union(*declarations(pyproject_text).values())


def declared_for_shipping(pyproject_text: str) -> set[str]:
    """What a user's install can have: runtime dependencies and feature
    extras, not the development ones."""
    return set().union(*(names for section, names in declarations(pyproject_text).items()
                         if section.lower() not in DEVELOPMENT_EXTRAS))


def forbidden_declarations(names: set[str]) -> list[str]:
    ours = {n for n in names if n.replace("-", "_").startswith(OURS)}
    allowed = set(OWN.values()) | set(BASES.values())
    return sorted(ours - allowed)


def shipped_roots(pyproject_text: str) -> list[Path]:
    """Where the shipped code lives, as the build configuration says."""
    tool = tomllib.loads(pyproject_text).get("tool", {})
    roots = []
    if "python-source" in tool.get("maturin", {}):
        roots.append(tool["maturin"]["python-source"])
    roots += tool.get("setuptools", {}).get("packages", {}).get("find", {}).get("where", [])
    return [ROOT / r for r in roots] or [ROOT / "src"]


def unshippable_bases(imports: list[str], pyproject_text: str, bases: dict | None = None) -> list[str]:
    """Bases the shipped code imports that a user's install would not have."""
    bases = BASES if bases is None else bases
    available = declared_for_shipping(pyproject_text)
    return sorted({name for name in imports if name in bases and bases[name] not in available})


PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_the_dependencies_are_stated_statically():
    assert static_problems(PYPROJECT) == []


def test_no_product_is_imported():
    found = [f"{path.relative_to(ROOT)}:{line}: {name}"
             for path in _python_files()
             for line, name in forbidden_imports(path.read_text(encoding="utf-8"))]
    assert found == []


def test_no_product_is_declared():
    assert forbidden_declarations(declared(PYPROJECT)) == []


def test_every_base_imported_is_declared():
    names = declared(PYPROJECT)
    undeclared = sorted({
        f"{name} ({BASES[name]}) in {path.relative_to(ROOT)}"
        for path in _python_files()
        for _, name in imported(path.read_text(encoding="utf-8"))
        if name in BASES and BASES[name] not in names
    })
    assert undeclared == []


def test_every_base_the_shipped_code_imports_reaches_a_user():
    roots = [r for r in shipped_roots(PYPROJECT) if r.is_dir()]
    assert roots, "no shipped code found where the build configuration points"
    imports = [name for path in _python_files(*roots)
               for _, name in imported(path.read_text(encoding="utf-8"))]
    assert unshippable_bases(imports, PYPROJECT) == []


# -- planted ------------------------------------------------------------------


@pytest.mark.parametrize("source", [
    "import lisaba",
    "from lisaba.core import x",
    "def f():\n    from kumbukumbu_asmis.rest_client import RestClient",
    "try:\n    import kumbukumbu_saas\nexcept ImportError:\n    pass",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import jagora",
    "importlib.import_module('nazelo.core')",
    "pytest.importorskip('lisaba')",
])
def test_a_planted_import_is_reported(source):
    assert forbidden_imports(source), source


@pytest.mark.parametrize("source", [
    "import os",
    "from . import sibling",
] + [f"import {name}" for name in OWN] + [f"import {name}" for name in BASES])
def test_what_it_may_import_is_not_reported(source):
    assert forbidden_imports(source) == []


def test_a_planted_declaration_is_reported():
    names = declared("""
[project]
name = "x"
dependencies = ["httpx>=0.27", "lisaba>=0.1", "Kumbukumbu_SaaS"]
[project.optional-dependencies]
engine = ["kumbukumbu-asmis>=0.1 ; python_version >= '3.12'"]
""")
    assert forbidden_declarations(names) == ["kumbukumbu-asmis", "kumbukumbu-saas", "lisaba"]


def test_dynamic_dependencies_are_refused(tmp_path):
    """A real setuptools layout whose extra comes from a file: read as
    static, it declares nothing; built, it requires lisaba."""
    (tmp_path / "engine.txt").write_text("lisaba>=0.1\n", encoding="utf-8")
    pyproject = """
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "x"
version = "0.1.0"
dynamic = ["optional-dependencies"]

[tool.setuptools.dynamic]
optional-dependencies.engine = { file = ["engine.txt"] }
"""
    (tmp_path / "pyproject.toml").write_text(pyproject, encoding="utf-8")

    assert forbidden_declarations(declared(pyproject)) == []
    assert static_problems(pyproject) == [
        "optional-dependencies is dynamic: computed by the build backend, unread here"
    ]


def test_a_pyproject_without_project_is_refused():
    assert static_problems("[tool.poetry]\nname = 'x'\n") == [
        "no [project] table: the dependencies would come from the build backend, unread"
    ]


def test_a_base_only_in_a_development_extra_does_not_reach_a_user():
    pyproject = """
[project]
name = "x"
dependencies = ["httpx"]
[project.optional-dependencies]
dev = ["{base}"]
feature = ["{other}"]
""".format(base="lisaba-llm", other="kumbukumbu-rag-sdk-py")
    bases = {"lisaba_llm": "lisaba-llm", "kumbukumbu_rag_sdk": "kumbukumbu-rag-sdk-py"}
    assert unshippable_bases(["lisaba_llm", "kumbukumbu_rag_sdk"], pyproject, bases) == ["lisaba_llm"]


def test_what_the_dynamic_fixture_really_declares(tmp_path, monkeypatch):
    """The same layout, built by setuptools: the extra does require lisaba,
    which is why a dynamic declaration is refused rather than read as empty."""
    build_meta = pytest.importorskip("setuptools.build_meta")
    (tmp_path / "engine.txt").write_text("lisaba>=0.1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("""
[project]
name = "x"
version = "0.1.0"
dynamic = ["optional-dependencies"]

[tool.setuptools]
py-modules = []

[tool.setuptools.dynamic]
optional-dependencies.engine = { file = ["engine.txt"] }
""", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "meta"
    out.mkdir()
    info = build_meta.prepare_metadata_for_build_wheel(str(out))
    metadata = (out / info / "METADATA").read_text(encoding="utf-8")
    assert "Requires-Dist: lisaba>=0.1; extra == \"engine\"" in metadata
