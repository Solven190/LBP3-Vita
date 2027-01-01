"""Synthetic PRX structures: module info, NID tables, relocations."""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "elf"))
import analyze_elf as elf

BASE = 0x10000
SIZE = 0x1000


def build(e_type=0xFFA4, proc_param=False):
    data = bytearray(SIZE)
    phnum = 3 if proc_param else 2
    # ELF header
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 2
    data[6] = 1
    struct.pack_into(">HHIQQQIHHHHHH", data, 16,
                     e_type, 21, 1, BASE + 0x100, 64, 0, 0, 64, 56, phnum,
                     64, 0, 0)
    # PT_LOAD covering the whole file; p_paddr is the module info offset.
    struct.pack_into(">IIQQQQQQ", data, 64,
                     1, 5, 0, BASE, 0x200, SIZE, SIZE, 0x10000)
    # PT_SCE_PPURELA at 0x600, three entries.
    struct.pack_into(">IIQQQQQQ", data, 64 + 56,
                     0x700000A4, 4, 0x600, BASE + 0x600, BASE + 0x600,
                     72, 72, 8)
    if proc_param:
        struct.pack_into(">IIQQQQQQ", data, 64 + 112,
                         0x60000002, 4, 0x500, BASE + 0x500, BASE + 0x500,
                         0x20, 0x20, 4)
        struct.pack_into(">IIIIIIII", data, 0x500,
                         0x20, 0x1B434CEC, 1, 0,
                         BASE + 0x240, BASE + 0x25C,
                         BASE + 0x280, BASE + 0x2AC)
    # Module info at 0x200.
    struct.pack_into(">HBB", data, 0x200, 0, 1, 2)
    data[0x204:0x204 + 16] = b"synthetic_module"
    struct.pack_into(">IIIII", data, 0x220,
                     BASE + 0x400, BASE + 0x240, BASE + 0x25C,
                     BASE + 0x280, BASE + 0x2AC)
    # Export library entry at 0x240: 2 functions, 1 variable.
    data[0x240] = 0x1C
    struct.pack_into(">HHHHH", data, 0x242, 1, 0, 2, 1, 0)
    struct.pack_into(">III", data, 0x250, BASE + 0x300, BASE + 0x320,
                     BASE + 0x340)
    data[0x300:0x300 + 20] = b"libsynthetic_export\x00"
    struct.pack_into(">III", data, 0x320, 0x11111111, 0x22222222, 0x33333333)
    struct.pack_into(">III", data, 0x340, BASE + 0x10, BASE + 0x20, BASE + 0x30)
    # Import library entry at 0x280: 2 functions, 1 variable, 1 TLS.
    struct.pack_into(">HHHHHH", data, 0x280, 0x2C, 1, 0, 2, 1, 1)
    struct.pack_into(">IIIIIII", data, 0x290,
                     BASE + 0x360, BASE + 0x380, BASE + 0x390,
                     BASE + 0x3A0, BASE + 0x3B0, BASE + 0x3C0, BASE + 0x3D0)
    data[0x360:0x360 + 14] = b"cellSynthetic\x00"
    struct.pack_into(">II", data, 0x380, 0xAAAAAAAA, 0xBBBBBBBB)
    struct.pack_into(">II", data, 0x390, BASE + 0x100, BASE + 0x110)
    struct.pack_into(">I", data, 0x3A0, 0xCCCCCCCC)
    struct.pack_into(">I", data, 0x3B0, BASE + 0x200)
    struct.pack_into(">I", data, 0x3C0, 0xDDDDDDDD)
    struct.pack_into(">I", data, 0x3D0, BASE + 0x300)
    # Relocations: ADDR32, ADDR16_LO, ADDR16_HA; patched segment 0,
    # symbol segment 0.
    for i, r_type in enumerate((1, 4, 6)):
        struct.pack_into(">QQq", data, 0x600 + i * 24,
                         0x40 + i * 4, r_type, 0x500 + i * 4)
    return data


class PrxTests(unittest.TestCase):
    def test_valid_module_info_tables_and_relocations(self):
        report = elf.analyze(bytes(build()))
        self.assertEqual(report["errors"], [])
        prx = report["prx"]
        self.assertEqual(prx["info"]["source"], "module_info")
        self.assertEqual(prx["info"]["name"], "synthetic_module")
        self.assertEqual(prx["info"]["version"], [1, 2])
        export = prx["exports"][0]
        self.assertEqual(export["library"], "libsynthetic_export")
        self.assertEqual(export["nids"], [0x11111111, 0x22222222, 0x33333333])
        self.assertEqual(export["entries"][0], BASE + 0x10)
        library = prx["imports"][0]
        self.assertEqual(library["library"], "cellSynthetic")
        self.assertEqual(library["func_nids"], [0xAAAAAAAA, 0xBBBBBBBB])
        self.assertEqual(library["var_nids"], [0xCCCCCCCC])
        self.assertEqual(library["tls_nids"], [0xDDDDDDDD])
        self.assertEqual(
            [r["type"] for r in report["relocations"]],
            ["R_PPC64_ADDR32", "R_PPC64_ADDR16_LO", "R_PPC64_ADDR16_HA"])
        self.assertEqual(report["relocations"][0]["addend"], 0x500)

    def test_proc_prx_param_tables(self):
        report = elf.analyze(bytes(build(e_type=2, proc_param=True)))
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["prx"]["info"]["source"], "proc_prx_param")
        self.assertEqual(report["prx"]["imports"][0]["library"],
                         "cellSynthetic")

    def test_bad_proc_prx_param_magic_named(self):
        data = build(e_type=2, proc_param=True)
        struct.pack_into(">I", data, 0x504, 0xDEADBEEF)
        report = elf.analyze(bytes(data))
        self.assertIsNone(report["prx"])
        self.assertTrue(any("magic" in e for e in report["errors"]))

    def test_truncated_libstub_named(self):
        data = build()
        struct.pack_into(">I", data, 0x22C, BASE + 0x290)  # stub bottom cut
        report = elf.analyze(bytes(data))
        self.assertTrue(any("libstub entry 0 truncated" in e
                            for e in report["errors"]))

    def test_nid_table_outside_file_named(self):
        data = build()
        struct.pack_into(">I", data, 0x294, BASE + 0xFF00)  # func NID table
        report = elf.analyze(bytes(data))
        self.assertEqual(report["prx"]["imports"][0]["func_nids"], [])
        self.assertTrue(any("function NID" in e for e in report["errors"]))

    def test_absurd_export_counts_not_followed(self):
        data = build()
        struct.pack_into(">HHH", data, 0x246, 0xFFFF, 0xFFFF, 0xFFFF)
        report = elf.analyze(bytes(data))
        self.assertEqual(report["prx"]["exports"][0]["nids"], [])
        self.assertTrue(any("absurd" in e for e in report["errors"]))

    def test_small_libent_size_named(self):
        data = build()
        data[0x240] = 0x10
        report = elf.analyze(bytes(data))
        self.assertTrue(any("libent entry 0 size 16 below" in e
                            for e in report["errors"]))

    def test_libstub_size_past_table_named(self):
        data = build()
        struct.pack_into(">H", data, 0x280, 0x40)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("runs past table end" in e
                            for e in report["errors"]))

    def test_library_name_outside_load_named(self):
        data = build()
        struct.pack_into(">I", data, 0x290, 0xDEAD0000)
        report = elf.analyze(bytes(data))
        self.assertEqual(report["prx"]["imports"][0]["library"], "")
        self.assertTrue(any("name address" in e for e in report["errors"]))

    def test_relocation_segment_index_out_of_range(self):
        data = build()
        struct.pack_into(">Q", data, 0x608, (9 << 32) | 1)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("segment index" in e for e in report["errors"]))
        self.assertEqual(len(report["relocations"]), 3)

    def test_relocation_table_not_multiple_named(self):
        data = build()
        struct.pack_into(">Q", data, 64 + 56 + 32, 70)  # segment filesz
        report = elf.analyze(bytes(data))
        self.assertTrue(any("not a multiple" in e for e in report["errors"]))

    def test_plain_executable_has_no_prx(self):
        report = elf.analyze(bytes(build(e_type=2)))
        self.assertIsNone(report["prx"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["relocations"]), 3)


if __name__ == "__main__":
    unittest.main()
