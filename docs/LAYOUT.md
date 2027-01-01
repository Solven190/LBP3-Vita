# Runtime and converter layout

The design on paper, before engine code starts. Each folder has one
job and a clear boundary; nothing reaches across a boundary except
through the interface named here.

## Converter (`tools/`, Python, runs on a computer)

```text
tools/
  inspect/     reads a game folder or ISO, reports its contents
  elf/         analyzes a decrypted executable and its PRX tables,
               loads segments and applies relocations, names a SELF
  extract/     unpacks the user's copy into a working tree
  recompile/   drives PPU and SPU static recompilation to C/C++
  bake/        textures, geometry, audio and level data to Vita packs
  pack/        writes the final data packs and their manifest
  common/      shared paths, logging and report types
```

- Input is only the user's own copy. Output is data packs plus a
  manifest with sizes and hashes; no game file enters the repository.
- Each step reads the previous step's output folder and can be rerun
  alone. A step that fails names the file and the reason.

## Runtime (`engine/`, C++20, runs on Vita)

```text
engine/
  main.cpp       entry point, wires the parts below together
  guest/         recompiled game code interface and guest memory
  kernel/        LV2 services: threads, mutexes, time, memory
  services/      cellFs, cellPad, cellAudio, cellSaveData and peers
  spu/           SPU programs, local store, DMA and channels
  rsx/           RSX command translation, no graphics API knowledge
  renderer/      SceGxm surfaces, pipelines, textures, presentation
  platform/      Vita system calls, files under ux0:data, input, audio
  counters/      frame time, memory and loading measurements
```

- `guest/` owns the recompiled code's view of memory. Services never
  touch guest memory except through it.
- `rsx/` turns RSX commands into renderer-neutral draw descriptions.
  `renderer/` is the only folder that calls SceGxm.
- `platform/` is the only folder that calls Vita system APIs directly,
  so the same runtime can be built for Linux in phase 1 with a second
  platform folder instead of `#ifdef` spread through the code.
- `counters/` is always compiled in. Performance claims come from its
  numbers, never from feel.

## Tests (`tests/`)

One folder per test. Host tests run on Linux, emulator tests build a
VPK and run in Vita3K. Synthetic data only; a test never needs game
files.

## Reuse decision: ps3recomp

Checked 2027-01-01 against the official repository
(github.com/sp00nznet/ps3recomp, commit 46c7d729). Its own code is MIT
licensed (copyright Ned Heller / sp00nznet), so reuse is legal with the
copyright and licence notice kept. Two limits shape the decision:

- Its `third_party/` parts carry their own licences and are not covered
  by the MIT grant. Nothing from there is reused without checking that
  part's licence first.
- It targets desktop: Windows, macOS arm64 and Linux, with D3D12,
  Metal and Vulkan renderers. There is no ARMv7 target and no SceGxm
  backend, and its runtime assumes desktop memory and threading.

Decision: study it as the reference for the recompilation pipeline
(ELF/PRX parsing, NID resolution, PPU and SPU lifting, HLE shape), and
reuse individual MIT parts only where they fit ARMv7 and Vita limits,
recording each reuse here with its notice. Written from scratch for
this project: the ARMv7 code generation choices, the Vita platform
layer, the SceGxm renderer, the RSX-to-SceGxm translation, the asset
baker, and every part whose desktop assumptions break the memory and
frame budget in [BUDGET.md](BUDGET.md).
