"""Unit tests for tools/inspect on synthetic data only."""

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "inspect"))
import inspect_game as game_inspect

SECTOR = 2048


def make_sfo(fields):
    """Build a PARAM.SFO from {key: str|int} in sorted key order."""
    keys = sorted(fields)
    key_table = b""
    key_offsets = []
    for key in keys:
        key_offsets.append(len(key_table))
        key_table += key.encode() + b"\x00"
    while len(key_table) % 4:
        key_table += b"\x00"
    data_table = b""
    entries = []
    for key, key_rel in zip(keys, key_offsets):
        value = fields[key]
        if isinstance(value, int):
            raw = struct.pack("<i", value)
            fmt = game_inspect.SFO_FORMAT_INT32
        else:
            raw = value.encode() + b"\x00"
            fmt = game_inspect.SFO_FORMAT_UTF8
        total = (len(raw) + 3) // 4 * 4
        entries.append((key_rel, fmt, len(raw), total, len(data_table)))
        data_table += raw + b"\x00" * (total - len(raw))
    key_offset = 20 + len(keys) * 16
    data_offset = key_offset + len(key_table)
    header = game_inspect.SFO_MAGIC + struct.pack(
        "<IIII", 0x101, key_offset, data_offset, len(keys))
    index = b"".join(struct.pack("<HHIII", *entry) for entry in entries)
    return header + index + key_table + data_table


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


def make_iso(sfo_bytes):
    """Build a minimal ISO9660 image: PS3_GAME/PARAM.SFO and USRDIR/EBOOT.BIN."""
    root = (dir_record(b"\x00", 20, SECTOR, True)
            + dir_record(b"\x01", 20, SECTOR, True)
            + dir_record("PS3_GAME", 21, SECTOR, True))
    ps3_game = (dir_record(b"\x00", 21, SECTOR, True)
                + dir_record(b"\x01", 20, SECTOR, True)
                + dir_record("PARAM.SFO;1", 23, len(sfo_bytes), False)
                + dir_record("USRDIR", 22, SECTOR, True))
    usrdir = (dir_record(b"\x00", 22, SECTOR, True)
              + dir_record(b"\x01", 21, SECTOR, True)
              + dir_record("EBOOT.BIN;1", 24, 4, False))
    image = bytearray(25 * SECTOR)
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
    image[23 * SECTOR:23 * SECTOR + len(sfo_bytes)] = sfo_bytes
    image[24 * SECTOR:24 * SECTOR + 4] = b"FAKE"
    return bytes(image)


class FolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, data):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def test_complete_folder(self):
        self.write("PS3_GAME/PARAM.SFO",
                   make_sfo({"TITLE": "Synthetic Game", "TITLE_ID": "TEST00001",
                             "CATEGORY": "DG", "APP_VER": "01.00"}))
        self.write("PS3_GAME/USRDIR/EBOOT.BIN", b"FAKE")
        self.write("PS3_GAME/USRDIR/data/level 01.bin", b"x" * 10)
        report = game_inspect.inspect(self.root)
        self.assertEqual(report["file_count"], 3)
        self.assertTrue(report["has_eboot"])
        self.assertTrue(report["has_param_sfo"])
        self.assertEqual(report["param_sfo"]["TITLE"], "Synthetic Game")
        self.assertEqual(report["param_sfo"]["TITLE_ID"], "TEST00001")
        self.assertEqual(report["errors"], [])

    def test_eboot_kind_reported(self):
        self.write("PS3_GAME/USRDIR/EBOOT.BIN", b"SCE\x00" + bytes(60))
        report = game_inspect.inspect(self.root)
        self.assertEqual(report["eboot_kind"], "self")
        elf_header = bytearray(64)
        elf_header[0:4] = b"\x7fELF"
        elf_header[4] = 2
        elf_header[5] = 2
        struct.pack_into(">H", elf_header, 18, 21)
        self.write("PS3_GAME/USRDIR/EBOOT.BIN", bytes(elf_header))
        report = game_inspect.inspect(self.root)
        self.assertEqual(report["eboot_kind"], "elf64-ppc64-be")
        self.assertEqual(report["errors"], [])

    def test_missing_pieces(self):
        self.write("PS3_GAME/USRDIR/readme.txt", b"hello")
        report = game_inspect.inspect(self.root)
        self.assertFalse(report["has_eboot"])
        self.assertFalse(report["has_param_sfo"])
        self.assertEqual(report["param_sfo"], {})
        self.assertEqual(report["errors"], [])

    def test_corrupt_sfo(self):
        self.write("PS3_GAME/PARAM.SFO", b"not an sfo at all")
        self.write("PS3_GAME/USRDIR/EBOOT.BIN", b"FAKE")
        report = game_inspect.inspect(self.root)
        self.assertTrue(report["has_param_sfo"])
        self.assertEqual(report["param_sfo"], {})
        self.assertEqual(len(report["errors"]), 1)

    def test_weird_paths_and_int_field(self):
        self.write("PS3_GAME/PARAM.SFO",
                   make_sfo({"TITLE": "لعبة تجريبية", "RESOLUTION": 720}))
        self.write("PS3_GAME/USRDIR/ملف بمسافات (1).bin", b"y")
        report = game_inspect.inspect(self.root)
        self.assertEqual(report["param_sfo"]["TITLE"], "لعبة تجريبية")
        self.assertEqual(report["param_sfo"]["RESOLUTION"], 720)
        self.assertEqual(report["errors"], [])

    def test_symlink_not_followed(self):
        outside = self.write("outside.bin", b"secret")
        os.makedirs(os.path.join(self.root, "PS3_GAME"), exist_ok=True)
        os.symlink(outside, os.path.join(self.root, "PS3_GAME", "link.bin"))
        report = game_inspect.inspect(self.root)
        paths = [item["path"] for item in report["files"]]
        self.assertNotIn("PS3_GAME/link.bin", paths)
        self.assertTrue(any("symlink" in e for e in report["errors"]))

    def test_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            game_inspect.inspect(os.path.join(self.root, "nope"))


class IsoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def write_iso(self, data):
        path = os.path.join(self.tmp.name, "game.iso")
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def test_iso_tree_and_sfo(self):
        path = self.write_iso(make_iso(make_sfo({"TITLE": "ISO Game",
                                                 "TITLE_ID": "TEST00002"})))
        report = game_inspect.inspect(path)
        self.assertEqual(report["kind"], "iso")
        self.assertTrue(report["has_eboot"])
        self.assertTrue(report["has_param_sfo"])
        self.assertEqual(report["param_sfo"]["TITLE_ID"], "TEST00002")
        paths = [item["path"] for item in report["files"]]
        self.assertIn("PS3_GAME/USRDIR/EBOOT.BIN", paths)
        self.assertEqual(report["errors"], [])

    def test_not_an_iso(self):
        path = self.write_iso(b"x" * 4096)
        report = game_inspect.inspect(path)
        self.assertEqual(report["file_count"], 0)
        self.assertEqual(len(report["errors"]), 1)


class SfoTests(unittest.TestCase):
    def test_truncated(self):
        fields, errors = game_inspect.parse_param_sfo(b"\x00PSF\x01")
        self.assertEqual(fields, {})
        self.assertEqual(len(errors), 1)

    def test_offsets_outside_file(self):
        data = game_inspect.SFO_MAGIC + struct.pack("<IIII", 0x101, 9999, 9999, 3)
        fields, errors = game_inspect.parse_param_sfo(data)
        self.assertEqual(fields, {})
        self.assertEqual(len(errors), 1)


if __name__ == "__main__":
    unittest.main()
