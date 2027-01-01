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
- Memory and performance budget written in
  [docs/BUDGET.md](BUDGET.md): 320 MB main and 104 MB CDRAM design
  ceilings, a 33.3 ms frame split, and dynamic resolution steps.
- Shader path settled by experiment: Sony's compiler and runtime module
  are unavailable here, and the open `vcg` compiler compiled custom
  shaders that drew 600 frames in Vita3K. The test is in
  `tests/shader`.
- Phase 0 is closed. Phase 1 starts with the work that needs no game
  files; proving the game itself needs a legally owned PS3 copy.

## Not proven yet

- Anything on a real Vita: performance, graphics and timing are emulator
  results only.
- Real input, PGF text and audio in the toolchain test.
- Anything about LittleBigPlanet 3 itself. No game files have been used,
  and a small test application does not prove the game can be ported.
- A playable build needs a legally owned PS3 copy to convert from.
