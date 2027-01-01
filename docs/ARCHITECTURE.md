# Architecture

## Shape

```text
Your PS3 copy (ISO or disc folder)
        |
        v
Converter (Python, runs on a computer)
  - reads the game's code and data
  - statically recompiles PPU and SPU code ahead of time
  - bakes textures, geometry, audio and level data into Vita packs
        |
        v
Vita application (VPK, C++20)
  - recompiled game code running on the ARM processor
  - runtime standing in for PlayStation 3 system services
  - RSX graphics work translated to native SceGxm
  - converted data packs read from ux0:data
```

The Vita never emulates a PlayStation 3 and never reads the ISO. The ISO
is only the converter's input on a computer.

## Decisions

- Engine language is C++20, with C only at the Vita system API boundary.
  Static recompilation output is C/C++ and the Vita and SceGxm APIs are C,
  so this keeps one language between the game code and the runtime.
- The renderer talks to SceGxm directly. vitaGL, an OpenGL wrapper over
  SceGxm, stays a possible prototype and comparison path, not the final
  renderer, because the final engine needs direct control of CPU cost and
  memory.
- The converter is Python. A baking step moves to C++ only when a measured
  bottleneck requires it.
- Target frame rate is 30 FPS, the original game's pace, at up to
  960x544 with dynamic resolution when a scene needs it.
- Online play is last. The single-player game, Create Mode and level
  compatibility come first, in that order.

## Main risks

1. SPU programs for physics, tasks, audio and video, and their timing on
   ARMv7.
2. Size and speed of recompiled PPU code on the Vita Cortex-A9, compared
   with the strong PCs where PlayStation 3 recompilation is proven.
3. RSX to SceGxm translation, including the shader path.
4. Memory: 512 MB main RAM and 128 MB graphics memory for levels built
   for a home console.
5. Create Mode logic and compatibility with levels from the first two
   games.
