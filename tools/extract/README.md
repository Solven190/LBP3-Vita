# extract

Copies named files from a PS3 game folder or ISO from your own copy
into a private working folder, without any keys or decryption.

```text
python3 tools/extract/extract_game.py /path/to/game.iso /path/to/work \
    --file PS3_GAME/USRDIR/EBOOT.BIN --file PS3_GAME/PARAM.SFO
```

Only the files asked for are copied, by relative path, streamed in
chunks so a large file never loads whole into memory. The report
names every file extracted with its size and SHA-256 hash. Paths that
escape the copy or the working folder are refused, symlinks are not
followed, the working folder may not sit inside the copy, and an
existing file is never overwritten unless `--overwrite` is given.
Every request is checked before anything is written, so one bad
request extracts nothing. Exit code is 0 on success, 1 when a request
was refused, and 2 when the source does not exist.

Tests use synthetic data only:

```text
python3 -m unittest discover -s tests/extract -v
```
