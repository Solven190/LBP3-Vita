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

Not yet: floating point, AltiVec/VMX, SPRs beyond LR/CTR, XER and
overflow forms, load/store update and string forms, and function
boundary discovery. Each arrives with its own tests, driven by what
real code actually uses.
