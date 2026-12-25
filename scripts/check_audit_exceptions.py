#!/usr/bin/env python3
"""Every ignored advisory is documented, and every exception expires.

`.cargo/audit.toml` can silence an advisory with one line. Nothing then reports
it again, on any run, ever — which is fine for a decision somebody made and
recorded, and is how a real vulnerability comes to sit in a lockfile for a year
otherwise.

So an id in `ignore` must have a block in `docs/AUDIT-EXCEPTIONS.md` carrying a
reason, an owner and an expiry date, and that date must not have passed. This
runs in the `security` job and exits non-zero when any of that is untrue.

Run it by hand the same way: `python3 scripts/check_audit_exceptions.py`.
"""

from __future__ import annotations

import datetime as dt
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIT = ROOT / ".cargo" / "audit.toml"
REGISTER = ROOT / "docs" / "AUDIT-EXCEPTIONS.md"

#: `RUSTSEC-2024-0001`, as `cargo audit` names them.
_ID = re.compile(r"RUSTSEC-\d{4}-\d{4}")
_DATE = re.compile(r"\*\*Expires:\*\*\s*(\d{4}-\d{2}-\d{2})")


def ignored_ids(text: str) -> list[str]:
    """The ids inside `ignore = [...]`, comments excluded."""
    body = re.search(r"ignore\s*=\s*\[(.*?)\]", text, re.S)
    if not body:
        return []
    without_comments = "\n".join(
        line.split("#", 1)[0] for line in body.group(1).splitlines()
    )
    return _ID.findall(without_comments)


def blocks(text: str) -> dict[str, str]:
    """Each `## RUSTSEC-…` heading mapped to the text beneath it."""
    out: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        heading = re.match(r"##\s+(RUSTSEC-\d{4}-\d{4})\s*$", line.strip())
        if heading:
            if current:
                out[current] = "\n".join(lines)
            current = heading.group(1)
            lines = []
        elif current:
            lines.append(line)
    if current:
        out[current] = "\n".join(lines)
    return out


def main() -> int:
    if not AUDIT.is_file():
        print(f"✗ {AUDIT.relative_to(ROOT)} is missing — every advisory would be raised")
        return 1

    ids = ignored_ids(AUDIT.read_text(encoding="utf-8"))
    if not ids:
        print("✓ no audit exceptions — nothing is being passed over")
        return 0

    if not REGISTER.is_file():
        print(f"✗ {len(ids)} advisory ignored and {REGISTER.relative_to(ROOT)} does not exist")
        return 1

    documented = blocks(REGISTER.read_text(encoding="utf-8"))
    today = dt.date.today()
    problems: list[str] = []

    for advisory in ids:
        block = documented.get(advisory)
        if block is None:
            problems.append(
                f"{advisory} is ignored and has no block in "
                f"{REGISTER.relative_to(ROOT)} — nobody has said why"
            )
            continue
        found = _DATE.search(block)
        if not found:
            problems.append(
                f"{advisory} has a block with no **Expires:** date. An exception "
                "that never expires is a permanent silence"
            )
            continue
        expires = dt.date.fromisoformat(found.group(1))
        if expires < today:
            problems.append(
                f"{advisory} expired on {expires}. Re-examine it and move the "
                "date, saying what you checked — or remove the ignore"
            )
        if "**Decided by:**" not in block:
            problems.append(f"{advisory} names nobody who decided it")

    for problem in problems:
        print(f"✗ {problem}")
    if problems:
        return 1

    print(f"✓ {len(ids)} audit exception(s), each documented and unexpired")
    return 0


if __name__ == "__main__":
    sys.exit(main())
