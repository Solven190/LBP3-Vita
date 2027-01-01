"""Unit tests for tools/elf on synthetic executables only.

The ELF fixture is built byte by byte here: ELF64, big-endian,
PowerPC64, two program headers, five sections, one needed library,
one imported symbol and one exported symbol.
"""

import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "elf"))
import analyze_elf as elf

BASE = 0x10000


def align(value, boundary=8):
    return (value + boundary - 1) // boundary * boundary


def make_elf():
    dynstr = b"\x00libcell.sprx\x00cellFsOpen\x00_start\x00"
    shstrtab = b"\x00.text\x00.dynstr\x00.dynsym\x00.shstrtab\x00"
    text = b"\x4e\x80\x00\x20" * 4

    ehdr_size = 64
    phoff = ehdr_size
    phnum = 2
    text_off = phoff + phnum * 56
    dynamic_off = text_off + len(text)
    dynstr_off = dynamic_off + 6 * 16
    dynsym_off = align(dynstr_off + len(dynstr))
    shstrtab_off = dynsym_off + 3 * 24
    shoff = align(shstrtab_off + len(shstrtab))
    shnum = 5
    total = shoff + shnum * 64
    entry = BASE + text_off

    dynamic = b"".join([
        struct.pack(">qQ", 1, dynstr.index(b"libcell.sprx")),  # DT_NEEDED
        struct.pack(">qQ", 5, BASE + dynstr_off),              # DT_STRTAB
        struct.pack(">qQ", 10, len(dynstr)),                   # DT_STRSZ
        struct.pack(">qQ", 6, BASE + dynsym_off),              # DT_SYMTAB
        struct.pack(">qQ", 11, 24),                            # DT_SYMENT
        struct.pack(">qQ", 0, 0),                              # DT_NULL
    ])
    symbols = b"".join([
        struct.pack(">IBBHQQ", 0, 0, 0, 0, 0, 0),
        struct.pack(">IBBHQQ", dynstr.index(b"cellFsOpen"), 0x12, 0, 0, 0, 0),
        struct.pack(">IBBHQQ", dynstr.index(b"_start"), 0x12, 0, 1,
                    entry, len(text)),
    ])

    def section(name, s_type, flags, addr, offset, size, link=0, info=0,
                entsize=0):
        return struct.pack(">IIQQQQIIQQ", shstrtab.index(name), s_type, flags,
                           addr, offset, size, link, info, 8, entsize)

    sections = b"".join([
        bytes(64),
        section(b".text", 1, 0x6, entry, text_off, len(text)),
        section(b".dynstr", 3, 0x2, BASE + dynstr_off, dynstr_off, len(dynstr)),
        section(b".dynsym", 11, 0x2, BASE + dynsym_off, dynsym_off,
                len(symbols), link=2, info=1, entsize=24),
        section(b".shstrtab", 3, 0, 0, shstrtab_off, len(shstrtab)),
    ])

    ident = elf.ELF_MAGIC + bytes([2, 2, 1, 0]) + bytes(8)
    header = ident + struct.pack(
        ">HHIQQQIHHHHHH", 2, elf.EM_PPC64, 1, entry, phoff, shoff, 0,
        ehdr_size, 56, phnum, 64, shnum, 4)
    phdrs = b"".join([
        struct.pack(">IIQQQQQQ", 1, 5, 0, BASE, BASE, total, total + 0x100,
                    0x10000),
        struct.pack(">IIQQQQQQ", 2, 6, dynamic_off, BASE + dynamic_off,
                    BASE + dynamic_off, len(dynamic), len(dynamic), 8),
    ])

    image = bytearray(total)
    image[0:len(header)] = header
    image[phoff:phoff + len(phdrs)] = phdrs
    image[text_off:text_off + len(text)] = text
    image[dynamic_off:dynamic_off + len(dynamic)] = dynamic
    image[dynstr_off:dynstr_off + len(dynstr)] = dynstr
    image[dynsym_off:dynsym_off + len(symbols)] = symbols
    image[shstrtab_off:shstrtab_off + len(shstrtab)] = shstrtab
    image[shoff:shoff + len(sections)] = sections
    return bytes(image)


class ElfTests(unittest.TestCase):
    def test_valid_elf(self):
        report = elf.analyze(make_elf())
        self.assertEqual(report["kind"], "elf64-ppc64-be")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["header"]["type"], "ET_EXEC")
        self.assertEqual(report["header"]["machine"], elf.EM_PPC64)
        self.assertEqual(report["entry"], BASE + 64 + 2 * 56)
        self.assertEqual([s["type"] for s in report["program_headers"]],
                         ["PT_LOAD", "PT_DYNAMIC"])
        self.assertEqual(report["program_headers"][0]["flags"], "r-x")
        self.assertEqual([s["name"] for s in report["sections"]],
                         ["", ".text", ".dynstr", ".dynsym", ".shstrtab"])
        self.assertEqual(report["needed_libraries"], ["libcell.sprx"])
        self.assertEqual([s["name"] for s in report["imports"]], ["cellFsOpen"])
        self.assertEqual([s["name"] for s in report["exports"]], ["_start"])
        self.assertEqual(report["exports"][0]["value"], report["entry"])

    def test_fake_self_is_named_not_decrypted(self):
        data = elf.SELF_MAGIC + bytes(200)
        report = elf.analyze(data)
        self.assertEqual(report["kind"], "self")
        self.assertIsNone(report["header"])
        self.assertEqual(report["program_headers"], [])
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("SELF", report["errors"][0])
        self.assertIn("does not decrypt", report["errors"][0])

    def test_unknown_and_empty(self):
        self.assertEqual(elf.classify(b""), "empty")
        self.assertEqual(elf.classify(b"NOPE" + bytes(60)), "unknown")
        self.assertEqual(len(elf.analyze(b"")["errors"]), 1)
        self.assertEqual(len(elf.analyze(b"NOPE" + bytes(60))["errors"]), 1)

    def test_truncated_header(self):
        report = elf.analyze(elf.ELF_MAGIC + bytes([2, 2, 1, 0]) + bytes(12))
        self.assertEqual(report["kind"], "elf")
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("truncated ELF header", report["errors"][0])

    def test_corrupt_encoding_refused(self):
        data = bytearray(make_elf())
        data[5] = 1
        report = elf.analyze(bytes(data))
        self.assertEqual(report["kind"], "elf")
        self.assertTrue(any("big-endian" in e for e in report["errors"]))
        self.assertEqual(report["program_headers"], [])

    def test_wrong_machine_named(self):
        data = bytearray(make_elf())
        struct.pack_into(">H", data, 18, 62)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("PowerPC64" in e for e in report["errors"]))

    def test_segment_outside_file(self):
        data = bytearray(make_elf())
        struct.pack_into(">Q", data, 64 + 32, len(data) + 0x1000)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("segment 0" in e and "outside file" in e
                            for e in report["errors"]))

    def test_section_outside_file(self):
        data = bytearray(make_elf())
        shoff = struct.unpack_from(">Q", data, 40)[0]
        struct.pack_into(">Q", data, shoff + 64 + 32, len(data) + 0x1000)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("section 1" in e and "outside file" in e
                            for e in report["errors"]))

    def test_truncated_program_headers(self):
        data = bytearray(make_elf())
        struct.pack_into(">Q", data, 32, len(data) - 10)
        report = elf.analyze(bytes(data))
        self.assertTrue(any("program header 0 outside file" in e
                            for e in report["errors"]))

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "EBOOT.BIN")
            with open(good, "wb") as handle:
                handle.write(make_elf())
            sealed = os.path.join(tmp, "sealed.bin")
            with open(sealed, "wb") as handle:
                handle.write(elf.SELF_MAGIC + bytes(64))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(elf.main([good]), 0)
                self.assertEqual(elf.main([good, "--json"]), 0)
                self.assertEqual(elf.main([sealed]), 1)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(elf.main([os.path.join(tmp, "nope")]), 2)


if __name__ == "__main__":
    unittest.main()
