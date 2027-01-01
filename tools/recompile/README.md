# PPU recompilation

Static recompilation of Cell PPU code to C++20, written from scratch
from the public PowerPC instruction formats. The reference decision
for ps3recomp (MIT, study only, no code copied) is in
[docs/LAYOUT.md](../../docs/LAYOUT.md).

- `ppu_decode.py` — table-driven decoder for a documented core set:
  arithmetic, logic, compares, loads and stores, branches, and
  LR/CTR moves. An unknown encoding raises `UnknownInstruction`
  naming its address and word; nothing is guessed.
- `ppu_lift.py` — generates one readable C++ function per block,
  running against `lbp3::PpuState` and `GuestMemory`
  (`engine/guest/ppu_state.hpp`). A branch outside the block sets
  `pc` and returns for the caller to dispatch. An unknown
  instruction or an out-of-arena address becomes a named trap.
- `ppu_functions.py` — discovers function boundaries from evidence
  only: known entry points and direct call targets seed functions,
  and each extent is the instructions reachable from its seed.
  Out-of-range or misaligned targets, unknown instructions, code
  falling off the image end and overlapping functions are named
  errors; indirect targets are recorded, never guessed.
- `ppu_dispatch.py` — generates the lifted chunks and a `pc`
  dispatcher. Every evidence address inside a function (seed,
  direct labels, call resume sites) dispatches, so returns and
  indirect branches to known entries work. An address with no
  chunk traps by name (`unknown_pc`), as does the step limit.

Not yet: floating point, AltiVec/VMX, SPRs beyond LR/CTR, XER and
overflow forms, and load/store update and string forms. Each
arrives with its own tests, driven by what real code actually uses.
