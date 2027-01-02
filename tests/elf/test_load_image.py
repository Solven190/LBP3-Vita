"""Synthetic ELF loading and SCE PPU relocation application."""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "elf"))
import load_image

BASE = 0x10008000
SPAN = 0x1080


def build(relocations, seg1_vaddr=0x1000, seg0_memsz=0x180,
          proc_param=True, proc_magic=0x13BCC5F6,
          malloc_pagesize=0x100000):
    data = bytearray(0x3000)
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 2
    data[6] = 1
    struct.pack_into(">HHIQQQIHHHHHH", data, 16,
                     2, 21, 1, 0x40, 64, 0, 0, 64, 56, 4, 64, 0, 0)
    # Segment 0: file bytes plus a zero-filled tail.
    struct.pack_into(">IIQQQQQQ", data, 64,
                     1, 5, 0x1000, 0, 0, 0x100, seg0_memsz, 0x1000)
    # Segment 1: data the relocations point into.
    struct.pack_into(">IIQQQQQQ", data, 64 + 56,
                     1, 6, 0x2000, seg1_vaddr, seg1_vaddr,
                     0x80, 0x80, 0x1000)
    # SCE PPU relocation table.
    struct.pack_into(">IIQQQQQQ", data, 64 + 112,
                     0x700000A4, 4, 0x2800, 0x2800, 0x2800,
                     len(relocations) * 24, len(relocations) * 24, 8)
    # PT_PROC_PARAM: size, magic, version, sdk_version,
    # primary_prio, primary_stacksize, malloc_pagesize, ppc_seg,
    # crash_dump_param_addr; segment holds one extra zero word.
    struct.pack_into(">IIQQQQQQ", data, 64 + 168,
                     0x60000001 if proc_param else 0,
                     0, 0x2900, 0x2900, 0x2900, 40, 40, 8)
    struct.pack_into(">IIIIIIIII", data, 0x2900,
                     36, proc_magic, 0x330000, 0x460001, 800,
                     0x40000, malloc_pagesize, 0, 0x10238)
    for i in range(0x100):
        data[0x1000 + i] = i & 0xFF
    for i in range(0x80):
        data[0x2000 + i] = 0xA0 + (i & 0x1F)
    # Instruction words whose fields the relocations patch.
    struct.pack_into(">I", data, 0x1044, 0x38600000)  # addi field at 0x46
    struct.pack_into(">I", data, 0x1048, 0x3C600000)  # addis field at 0x4a
    struct.pack_into(">I", data, 0x104C, 0x3C600000)  # addis field at 0x4e
    struct.pack_into(">I", data, 0x1050, 0x48000001)  # bl, link bit set
    struct.pack_into(">I", data, 0x1054, 0x41820000)  # bc conditional
    struct.pack_into(">I", data, 0x1058, 0xDEADBEEF)  # NONE sentinel
    for i, (offset, r_type, patched, symbol, addend) in enumerate(relocations):
        r_sym = (symbol << 8) | patched
        struct.pack_into(">QQq", data, 0x2800 + i * 24,
                         offset, (r_sym << 32) | r_type, addend)
    return bytes(data)


def valid_relocations():
    return [
        (0x40, 1, 0, 1, 0x20),    # ADDR32 -> segment 1 + 0x20
        (0x46, 4, 0, 1, 0x20),    # ADDR16_LO
        (0x4A, 5, 0, 1, 0x20),    # ADDR16_HI
        (0x4E, 6, 0, 1, 0x20),    # ADDR16_HA
        (0x50, 10, 0, 0, 0x80),   # REL24 -> segment 0 + 0x80
        (0x54, 11, 0, 0, 0x40),   # REL14 -> segment 0 + 0x40
        (0x58, 0, 0, 0, 0),       # NONE
        (0x120, 1, 0, 1, 0x30),   # ADDR32 inside the zero-filled tail
    ]


class LoadImageTests(unittest.TestCase):
    def test_load_and_apply_matches_expected_image(self):
        data = build(valid_relocations())
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["applied"], 8)
        self.assertEqual(result["base"], BASE)
        self.assertEqual(result["entry"], BASE + 0x40)

        expected = bytearray(SPAN)
        expected[0:0x100] = data[0x1000:0x1100]
        expected[0x1000:0x1080] = data[0x2000:0x2080]
        target = BASE + 0x1020
        struct.pack_into(">I", expected, 0x40, target)
        struct.pack_into(">H", expected, 0x46, target & 0xFFFF)
        struct.pack_into(">H", expected, 0x4A, target >> 16)
        struct.pack_into(">H", expected, 0x4E, (target + 0x8000) >> 16)
        struct.pack_into(">I", expected, 0x50, 0x48000031)
        struct.pack_into(">I", expected, 0x54, 0x4182FFEC)
        struct.pack_into(">I", expected, 0x120, BASE + 0x1030)
        self.assertEqual(result["image"], bytes(expected))
        # Zero-filled tail stays zero apart from the patched pointer.
        self.assertEqual(result["image"][0x100:0x120], bytes(0x20))

    def test_proc_param_malloc_pagesize_read(self):
        result = load_image.load_image(
            build([]), capacity=0x2000, base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["malloc_pagesize"], 0x100000)
        self.assertEqual(result["primary_stacksize"], 0x40000)

    def test_proc_param_absent_is_none_not_error(self):
        result = load_image.load_image(
            build([], proc_param=False), capacity=0x2000, base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertIsNone(result["malloc_pagesize"])

    def test_proc_param_bad_magic_named(self):
        result = load_image.load_image(
            build([], proc_magic=0x12345678),
            capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("PT_PROC_PARAM" in e and "magic" in e
                            for e in result["errors"]))

    def test_proc_param_bad_pagesize_named(self):
        result = load_image.load_image(
            build([], malloc_pagesize=0x12345),
            capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("malloc_pagesize" in e
                            for e in result["errors"]))

    def test_unknown_type_named_and_no_partial_image(self):
        relocations = valid_relocations() + [(0x60, 999, 0, 1, 0)]
        data = build(relocations)
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("999" in e and "unsupported" in e
                            for e in result["errors"]))

    def test_toc_type_named_unsupported_without_toc(self):
        data = build([(0x46, 50, 0, 1, 0x20)])
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("TOC16_HA" in e for e in result["errors"]))

    def test_target_outside_image_named(self):
        data = build([(0x40, 1, 0, 1, 0x9000)])
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("outside image" in e for e in result["errors"]))

    def test_patch_outside_segment_named(self):
        data = build([(0x180, 1, 0, 1, 0x20)])
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("outside segment 0" in e
                            for e in result["errors"]))

    def test_image_larger_than_capacity_named(self):
        data = build(valid_relocations())
        result = load_image.load_image(data, capacity=SPAN - 1, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("capacity" in e for e in result["errors"]))

    def test_overlapping_load_segments_named(self):
        data = build([], seg1_vaddr=0x100)
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("overlap" in e for e in result["errors"]))

    def test_overlapping_patches_named(self):
        data = build([(0x40, 1, 0, 1, 0x20), (0x42, 4, 0, 1, 0x20)])
        result = load_image.load_image(data, capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("overlap" in e for e in result["errors"]))

    def test_self_container_refused_by_name(self):
        result = load_image.load_image(b"SCE\x00" + bytes(64),
                                       capacity=0x2000, base=BASE)
        self.assertIsNone(result["image"])
        self.assertTrue(any("SELF" in e for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
