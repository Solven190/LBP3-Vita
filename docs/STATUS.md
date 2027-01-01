# Status

Updated 2027-01-01.

## Phase 0: feasibility and toolchain

- Feasibility study done. Route chosen: static recompilation of the PS3
  game's PPU and SPU code to ARMv7, a Vita runtime drawing with SceGxm,
  and a converter that bakes the player's own copy into Vita data packs.
- VitaSDK 2026.08.1 installed and verified: `arm-vita-eabi-gcc` 15.2.0
  and the VPK packaging tools.
- The toolchain test in `tests/toolchain` builds a VPK, installs in
  Vita3K, draws 600 frames, writes a log and a marker file, and exits
  cleanly. Screenshot and log were checked.
- Remaining in this phase: a written memory and performance budget for
  the first vertical slice, and a synthetic shader experiment to settle
  the GXP shader path.

## Not proven yet

- Anything on a real Vita: performance, graphics and timing are emulator
  results only.
- Real input, PGF text and audio in the toolchain test.
- Anything about LittleBigPlanet 3 itself. No game files have been used,
  and a small test application does not prove the game can be ported.
- A playable build needs a legally owned PS3 copy to convert from.
