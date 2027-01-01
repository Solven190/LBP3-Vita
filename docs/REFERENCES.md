# Reference projects

Checked 2027-01-01. These projects are references for method and behaviour.
Their code and assets are not copied into this repository; any future reuse
must respect the original license and be recorded here.

## What the heavy Vita ports actually prove

- **The Last of Us Portable** — a PlayStation 3 game shown on Vita as a
  playable prologue and proof of concept, targeting a steady 30 FPS with
  drops in busy scenes. It is not yet a finished full game, and its method
  is not publicly documented in detail.
- **Resident Evil 5, inFAMOUS and Tekken Tag Tournament 2 on Vita** — early
  community showcases with no release dates. Useful as evidence that heavy
  seventh-generation games are being attempted, not as a reusable method.
- **skate-3-vita** — a rebuilt Rust engine for the Xbox 360 game, with the
  player's own disc converted into Vita data packs and graphics reduced to
  fit. Proves the converter plus data-pack model.
- **OpenSK-Vita** — a from-scratch C++ engine that plays Skyrim from the
  player's own PC copy, drawing natively with SceGxm at 960x544. Proves a
  native SceGxm engine can be fast on Vita. Its own code is MIT licensed.
- **emergenceday** — a complete decompilation of Gears of War (Xbox 360)
  with a Vita port branch in public beta. Proves the decompile-then-port
  route, and its cost: tens of thousands of functions.

## PlayStation 3 recompilation

- **ps3recomp** — MIT licensed static recompilation toolkit for PS3 titles:
  PPU and SPU code translated ahead of time to C/C++, with HLE system
  services and RSX command translation to modern graphics APIs. It has no
  ARMv7 target and no SceGxm backend yet; both are work for this project.
- **LittleBigPlanet Collection** — LittleBigPlanet 1 is playable on PC via
  static recompilation, LittleBigPlanet 2 is in progress, and
  LittleBigPlanet 3 is still listed as coming soon. No public project has
  proven LittleBigPlanet 3 running by recompilation yet.

## Conclusion for this port

Most finished heavy Vita ports start from PC or Xbox 360 versions, not from
PS3 code. PlayStation 3 recompilation is proven on strong PCs, not yet on
the Vita's Cortex-A9. That gap — SPU programs, recompiled-code performance
on ARMv7, and RSX-to-SceGxm translation — is the main technical risk of
this project and is addressed phase by phase in [PLAN.md](PLAN.md).
