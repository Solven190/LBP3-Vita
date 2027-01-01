# inspect

Reads a PS3 game folder or ISO from your own copy and reports what is
inside, without modifying it and without any keys or decryption.

```text
python3 tools/inspect/inspect_game.py /path/to/game-folder
python3 tools/inspect/inspect_game.py /path/to/game.iso --json
```

The report lists every file with its size, says whether `EBOOT.BIN` and
`PARAM.SFO` are present, names the `EBOOT.BIN` kind from its first
bytes (`self`, `elf64-ppc64-be`, `elf`, `unknown` or `empty`; see
`tools/elf`), and prints the plain fields from `PARAM.SFO`
(title, title ID, version and similar). Symlinks are not followed.
Exit code is 0 when the copy looks complete, 1 when errors were found,
and 2 when the path does not exist.

Tests use synthetic data only:

```text
python3 -m unittest discover -s tests/inspect -v
```
