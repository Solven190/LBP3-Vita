# LBP3-Vita

An unofficial native port of LittleBigPlanet 3 (PlayStation 3) to PlayStation Vita.

This project does not emulate a PlayStation 3 on the Vita. The plan is to
statically recompile the PS3 game's code ahead of time to run on the Vita's
ARM processor, provide the system services it needs in a Vita runtime, draw
with SceGxm, and convert the player's own game data into lighter packs that
fit the Vita's memory.

## Status

Phase 0 is closed: feasibility, toolchain, budget and shader path are
proven on the emulator. Phase 1 is next; see
[docs/STATUS.md](docs/STATUS.md).

LittleBigPlanet 3 itself is not playable yet. No frame rate is promised
before it is measured.

## Game files

This repository contains no game files, assets, keys or converted data, and
none will be added. A playable build will require your own legally obtained
copy of the PlayStation 3 game and a converter that runs locally on it.

## Language and layout

- `engine/` — C++20 runtime and SceGxm renderer for the Vita. C is used only
  at the thin boundary to Vita system APIs.
- `tools/` — Python asset converter and analysis tools. Performance-critical
  baking tools may move to C++ when measurements require it.
- `tests/` — host and emulator tests.
- `docs/` — plan, architecture and reference notes.

C++ is the engine language because the static recompilation output is C/C++,
the Vita system and SceGxm APIs are C, and the closest native Vita engines
use C or C++ for direct control of memory, threads and NEON code paths.

## Plan

See [docs/PLAN.md](docs/PLAN.md) for the phase order,
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design,
[docs/STATUS.md](docs/STATUS.md) for what is proven, and
[CONTRIBUTING.md](CONTRIBUTING.md) for the working rules. Work proceeds
phase by phase, each phase ending at a tested gate: feasibility, Linux
proof, Vita engine and converter, one complete story level, the full
story, then Create Mode, compatibility and online last.

## License

Project code is MIT licensed; see [LICENSE](LICENSE). LittleBigPlanet is a
trademark of Sony Interactive Entertainment. This is an independent,
unofficial project and is not affiliated with or endorsed by Sony, Sumo
Digital or Media Molecule.
