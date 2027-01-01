# elf

Analyzes a decrypted PS3 executable from your own copy: ELF64,
big-endian, PowerPC64, as a decrypted `EBOOT.BIN` contains.

```text
python3 tools/elf/analyze_elf.py /path/to/EBOOT.BIN
python3 tools/elf/analyze_elf.py /path/to/EBOOT.BIN --json
```

The report covers the ELF header and entry point, program headers,
sections, needed libraries from the dynamic segment, and imported and
exported symbols from the standard symbol tables. Ranges that fall
outside the file are named as errors, not followed.

PS3 PRX structures are parsed by `prx.py` beside this tool: module
info for a relocatable PRX, the process PRX param segment of a fixed
executable, library export and import tables with their NID and entry
tables, and SCE PPU relocation tables from segments and sections.
NIDs are reported as numbers only; no NID name table is included.
Truncated tables, tables outside the file and absurd counts are named
as errors and not followed.

`load_image.py` beside it loads the PT_LOAD segments into a bounded
guest image (zero-filled tail, capacity checked, overlaps named) and
applies SCE PPU relocations atomically: NONE, ADDR32, ADDR16_LO/HI/HA
and REL24/REL14, with the documented segment-base-plus-addend value.
Any error returns no image rather than a partial one; unknown types,
TOC-relative types, standard RELA entries, targets outside the image
and patches outside their segment are named, not guessed.

A signed or encrypted SELF container is recognised by its magic and
reported by name. This tool holds no keys and decrypts nothing; a SELF
file must be decrypted by the copy's owner before analysis.

Exit code is 0 for a clean analysis, 1 when errors were found or the
file is a SELF or unknown format, and 2 when the path does not exist.

Tests use a synthetic ELF built byte by byte, plus a fake SELF:

```text
python3 -m unittest discover -s tests/elf -v
```
