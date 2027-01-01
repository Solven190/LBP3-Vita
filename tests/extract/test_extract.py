"""Unit tests for tools/extract on synthetic data only."""

import hashlib
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "tools", "extract"))
import extract_game

SECTOR = 2048


def dir_record(name, extent, size, is_dir):
    raw = name if isinstance(name, bytes) else name.encode()
    length = 33 + len(raw) + (0 if len(raw) % 2 else 1)
    record = bytearray(length)
    record[0] = length
    struct.pack_into("<I", record, 2, extent)
    struct.pack_into(">I", record, 6, extent)
    struct.pack_into("<I", record, 10, size)
    struct.pack_into(">I", record, 14, size)
    record[25] = 0x02 if is_dir else 0x00
    struct.pack_into("<H", record, 28, 1)
    record[32] = len(raw)
    record[33:33 + len(raw)] = raw
    return bytes(record)


def make_iso(files):
    """Minimal ISO9660 image: PS3_GAME/USRDIR/<files> at fixed extents."""
    names = sorted(files)
    root = (dir_record(b"\x00", 20, SECTOR, True)
            + dir_record(b"\x01", 20, SECTOR, True)
            + dir_record("PS3_GAME", 21, SECTOR, True))
    ps3_game = (dir_record(b"\x00", 21, SECTOR, True)
                + dir_record(b"\x01", 20, SECTOR, True)
                + dir_record("USRDIR", 22, SECTOR, True))
    usrdir = dir_record(b"\x00", 22, SECTOR, True) \
        + dir_record(b"\x01", 21, SECTOR, True)
    extent = 23
    placements = {}
    for name in names:
        usrdir += dir_record(name + ";1", extent, len(files[name]), False)
        placements[name] = extent
        extent += max(1, (len(files[name]) + SECTOR - 1) // SECTOR)
    image = bytearray(extent * SECTOR)
    descriptor = bytearray(SECTOR)
    descriptor[0] = 1
    descriptor[1:6] = b"CD001"
    descriptor[6] = 1
    root_record = dir_record(b"\x00", 20, SECTOR, True)
    descriptor[156:156 + len(root_record)] = root_record
    image[16 * SECTOR:17 * SECTOR] = descriptor
    image[20 * SECTOR:20 * SECTOR + len(root)] = root
    image[21 * SECTOR:21 * SECTOR + len(ps3_game)] = ps3_game
    image[22 * SECTOR:22 * SECTOR + len(usrdir)] = usrdir
    for name in names:
        start = placements[name] * SECTOR
        image[start:start + len(files[name])] = files[name]
    return bytes(image)


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.game = os.path.join(self.tmp.name, "game")
        self.dest = os.path.join(self.tmp.name, "work")
        os.makedirs(os.path.join(self.game, "PS3_GAME", "USRDIR"))
        self.eboot = b"\x7fELF" + bytes(range(256)) * 4
        self.sfo = b"\x00PSF" + b"\x00" * 100
        with open(os.path.join(self.game, "PS3_GAME", "USRDIR",
                               "EBOOT.BIN"), "wb") as handle:
            handle.write(self.eboot)
        with open(os.path.join(self.game, "PS3_GAME", "PARAM.SFO"),
                  "wb") as handle:
            handle.write(self.sfo)

    def read_dest(self, rel):
        with open(os.path.join(self.dest, *rel.split("/")), "rb") as handle:
            return handle.read()

    def test_folder_extract_with_hashes(self):
        report = extract_game.extract(
            self.game, self.dest,
            ["PS3_GAME/USRDIR/EBOOT.BIN", "PS3_GAME/PARAM.SFO"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["file_count"], 2)
        self.assertEqual(self.read_dest("PS3_GAME/USRDIR/EBOOT.BIN"),
                         self.eboot)
        by_path = {item["path"]: item for item in report["files"]}
        self.assertEqual(
            by_path["PS3_GAME/USRDIR/EBOOT.BIN"]["sha256"],
            hashlib.sha256(self.eboot).hexdigest())
        self.assertEqual(report["total_bytes"],
                         len(self.eboot) + len(self.sfo))

    def test_iso_extract(self):
        iso_path = os.path.join(self.tmp.name, "game.iso")
        with open(iso_path, "wb") as handle:
            handle.write(make_iso({"EBOOT.BIN": self.eboot,
                                   "DATA.BIN": b"payload" * 100}))
        report = extract_game.extract(
            iso_path, self.dest, ["PS3_GAME/USRDIR/EBOOT.BIN"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["kind"], "iso")
        self.assertEqual(self.read_dest("PS3_GAME/USRDIR/EBOOT.BIN"),
                         self.eboot)

    def test_missing_file_extracts_nothing(self):
        report = extract_game.extract(
            self.game, self.dest,
            ["PS3_GAME/USRDIR/EBOOT.BIN", "PS3_GAME/USRDIR/NOPE.BIN"])
        self.assertEqual(report["file_count"], 0)
        self.assertTrue(any("NOPE.BIN" in e for e in report["errors"]))
        self.assertFalse(os.path.exists(
            os.path.join(self.dest, "PS3_GAME", "USRDIR", "EBOOT.BIN")))

    def test_escape_paths_refused(self):
        for bad in ("../outside.bin", "PS3_GAME/../../outside.bin",
                    "/etc/passwd", "PS3_GAME\\USRDIR\\EBOOT.BIN"):
            report = extract_game.extract(self.game, self.dest, [bad])
            self.assertEqual(report["file_count"], 0, bad)
            self.assertTrue(report["errors"], bad)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp.name, "outside.bin")))

    def test_overwrite_refused_then_allowed(self):
        wanted = ["PS3_GAME/USRDIR/EBOOT.BIN"]
        first = extract_game.extract(self.game, self.dest, wanted)
        self.assertEqual(first["errors"], [])
        again = extract_game.extract(self.game, self.dest, wanted)
        self.assertEqual(again["file_count"], 0)
        self.assertTrue(any("already exists" in e
                            for e in again["errors"]))
        self.assertEqual(self.read_dest("PS3_GAME/USRDIR/EBOOT.BIN"),
                         self.eboot)
        forced = extract_game.extract(self.game, self.dest, wanted,
                                      overwrite=True)
        self.assertEqual(forced["errors"], [])
        self.assertEqual(forced["file_count"], 1)

    def test_large_file_streamed_in_chunks(self):
        big = bytes((i * 7) % 256 for i in range(3 * 1024 * 1024 + 13))
        with open(os.path.join(self.game, "PS3_GAME", "USRDIR", "BIG.BIN"),
                  "wb") as handle:
            handle.write(big)
        report = extract_game.extract(
            self.game, self.dest, ["PS3_GAME/USRDIR/BIG.BIN"],
            chunk_size=4096)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["files"][0]["size"], len(big))
        self.assertEqual(report["files"][0]["sha256"],
                         hashlib.sha256(big).hexdigest())
        self.assertEqual(self.read_dest("PS3_GAME/USRDIR/BIG.BIN"), big)

    def test_destination_inside_copy_refused(self):
        report = extract_game.extract(
            self.game, os.path.join(self.game, "work"),
            ["PS3_GAME/USRDIR/EBOOT.BIN"])
        self.assertEqual(report["file_count"], 0)
        self.assertTrue(any("inside the game copy" in e
                            for e in report["errors"]))

    def test_symlink_source_refused(self):
        link = os.path.join(self.game, "PS3_GAME", "USRDIR", "LINK.BIN")
        os.symlink(os.path.join(self.game, "PS3_GAME", "USRDIR",
                                "EBOOT.BIN"), link)
        report = extract_game.extract(
            self.game, self.dest, ["PS3_GAME/USRDIR/LINK.BIN"])
        self.assertEqual(report["file_count"], 0)
        self.assertTrue(any("symlink" in e for e in report["errors"]))

    def test_cli_exit_codes(self):
        ok = extract_game.main([self.game, self.dest, "--file",
                                "PS3_GAME/USRDIR/EBOOT.BIN"])
        self.assertEqual(ok, 0)
        missing = extract_game.main([self.game, self.dest, "--file",
                                     "PS3_GAME/USRDIR/NOPE.BIN"])
        self.assertEqual(missing, 1)
        absent = extract_game.main(
            [os.path.join(self.tmp.name, "nope"), self.dest,
             "--file", "EBOOT.BIN"])
        self.assertEqual(absent, 2)


if __name__ == "__main__":
    unittest.main()
