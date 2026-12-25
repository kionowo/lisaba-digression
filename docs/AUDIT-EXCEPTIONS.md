# Audit exceptions

Advisories `cargo audit` is told to pass over, and why.

**There are none.** That is the intended state: an ignore silences a real
finding on every run afterwards, so it is a decision with an owner and a date
rather than a line in a config file.

## Adding one

Two edits, and the build checks they agree:

1. `.cargo/audit.toml` — add the id to `ignore`.
2. This file — add a block in exactly this shape:

```
## RUSTSEC-0000-0000

- **Why it does not reach us:** the code path, concretely. Not "low severity".
- **Decided by:** a name.
- **Expires:** 2026-12-31
```

`scripts/check_audit_exceptions.py` runs in the `security` job and fails when an
ignored id has no block here, when a block has no `Expires:` date, or when that
date has passed. An exception that never expires is a finding nobody will look
at again.

## Renewing one

Move the date, and say in the block what you checked to justify moving it. An
expiry that is bumped without a re-examination is the same permanent silence
written more slowly.
