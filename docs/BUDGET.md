# Vertical slice budget

Design ceilings for the first vertical slice. Numbers are marked as
proven, calculated or assumed; the full reasoning is kept with the
project records.

## Memory

The Vita has 512 MB main RAM and 128 MB graphics memory. About 330 MB
of main RAM and 112 MB of CDRAM are usable by an application. The design
ceiling is stricter: **320 MB main and 104 MB CDRAM**, leaving margin
for fragmentation and application profile differences.

| Item | Ceiling |
| --- | --- |
| Game heap | 96 MB |
| Recompiled code and runtime | 64 MB |
| Resident textures | 58 MB |
| Geometry | 24 MB |
| Resident audio | 16 MB |
| Framebuffers and render targets | within the 104 MB CDRAM ceiling |

## Frame

30 FPS gives a 33.3 ms frame:

- Main game logic: at most 16 ms.
- Physics and tasks, in parallel: at most 8 ms.
- Render preparation: at most 4 ms.
- Audio and loading: at most 2 ms.
- GPU target: at most 25 ms, at most 600 draws and 350,000 triangles
  per frame.

## Resolution and assets

Dynamic resolution for gameplay: 960x544, then 816x462, 720x408 and
640x360. The interface stays at full resolution.

A 512x512 DXT5 texture with mipmaps is about 341 KB, so the texture
budget holds roughly 170 of them. Resident vertices are capped at
500,000.

## Shader path

Sony's shader compiler is not available in this environment, and the
runtime shader module is absent without Sony firmware files. The open
`vcg` compiler from the VitaSDK `vita/vgx` package compiled custom Cg
shaders and drew with them in Vita3K, with no Sony files. Decision:
`vcg` is the shader path, and final shader compilation is baked into
the converter ahead of time. Translating the game's own RSX shaders
into Cg that `vcg` accepts is phase 2 work and is not proven yet.
