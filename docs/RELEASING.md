# Releasing

A release is a `vX.Y.Z` tag. The tag builds and tests the wheels and attaches
them to a GitHub release; PyPI is a second, deliberate step, rehearsed first.
Everything runs in `.github/workflows/release.yml`.

## Once, before the first upload

PyPI uploads use Trusted Publishing: no token exists. On
<https://pypi.org/manage/account/publishing/>, a pending publisher for the
project `lisaba-digression`: owner `kionowo`, repository `lisaba-digression`,
workflow `release.yml`, no environment. The first upload creates the project.

## Each release

1. **The version, in the three manifests.** `pyproject.toml`,
   `rust/core/Cargo.toml` and `rust/python/Cargo.toml` carry the same number,
   which `python3 scripts/check_versions.py` checks. Date the release in
   `CHANGELOG.md` and write `docs/RELEASE-NOTES-X.Y.Z.md`.
2. **The tag.**

   ```bash
   git tag -a vX.Y.Z -m "lisaba-digression X.Y.Z" && git push origin vX.Y.Z
   ```

   The workflow refuses a tag that differs from the manifests, runs the whole
   CI, builds the wheels (Linux manylinux, Windows, macOS universal2) and the
   sdist, installs and tests each wheel on its own platform, and creates the
   GitHub release. Nothing reaches PyPI.
3. **The rehearsal**, on the tag, with the default `dry_run`:

   ```bash
   gh workflow run release.yml --ref vX.Y.Z
   ```

   The `PyPI preflight` job checks the files exactly as they would be uploaded:
   `twine check --strict`, then `scripts/check_distributions.py` (a wheel per
   platform, the version, CPython 3.12, the compiled extension, the licence
   and the notice). `Publish to PyPI` is skipped.
4. **The upload**, once the rehearsal is green:

   ```bash
   gh workflow run release.yml --ref vX.Y.Z -f dry_run=false
   ```

   The files the build jobs tested and the preflight checked go to PyPI. A
   run from a branch instead of a tag is refused. A version on PyPI is
   permanent: a file can be deleted, never replaced.
5. **After.** Check <https://pypi.org/project/lisaba-digression/>, then
   `pip install lisaba-digression` in a clean environment. Remove the
   "once 0.1.0 is published there" caveat from `docs/GETTING-STARTED.md` after
   the first release.
