# Contributing

## Rules

- No game files, assets, keys, firmware files or converted data in this
  repository, in any commit, ever. Bring your own legally obtained copy.
- One topic per commit. Do not mix a fix, a feature and documentation in
  one commit.
- Commit messages use `scope: short English description`, verb first, at
  most 70 characters, with a body explaining why. Example:
  `renderer: add SceGxm display surface`.
- Work follows the phase order in [docs/PLAN.md](docs/PLAN.md). A phase
  starts only after the previous phase gate is proven by tests.
- Every change is built and tested before it is pushed. Emulator results
  are reported as emulator results, never as real-hardware proof.
- Files are split by function and named for what they do. No file grows
  into a dumping ground, and no placeholder or experimental code is left
  behind.
- Comments are short functional labels in English, only where genuinely
  needed. Comments on unchanged code stay as they are.
- Reference projects are for behaviour and method. Their code and assets
  are not copied; any reuse must respect the original license and be
  recorded in [docs/REFERENCES.md](docs/REFERENCES.md).

## Layout

- `engine/` — C++20 Vita runtime and SceGxm renderer.
- `tools/` — Python converter and analysis tools.
- `tests/` — host and emulator tests, one folder per test.
- `docs/` — plan, architecture, status and references.
