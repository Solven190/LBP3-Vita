"""Synthetic embedded SPU image extraction tests.

An SPU image is an ELF32 big-endian executable with e_machine
EM_SPU (23), embedded in the PPU binary's load segments. These
tests build such an image inside a synthetic PPU ELF64, extract
it, lift it, compile the generated C++ with -Werror and compare
the run against the expected result. No game data.
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from spu_image import (  # noqa: E402
    extract_spu_images, lift_image, local_store_image)


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


# il r3, 40 ; ai r3, r3, 2 ; bi r0  -> r3 lanes 42, pc past the end
CODE = struct.pack(">III", ri16(0x081, 3, 40), ri10(0x1C, 3, 3, 2),
                   rr(0x1A8, 0, 0, 0))
DATA = bytes(range(16))


def spu_elf(entry=0, e_type=2, data_encoding=2, machine=23,
            segments=None):
    """ELF32 big-endian SPU executable with one PT_LOAD by default."""
    if segments is None:
        # Text and data in separate load segments, as linked.
        segments = [(116, 0, len(CODE), len(CODE), 5),
                    (128, 64, len(DATA), len(DATA) + 16, 6)]
    phoff = 52
    size = phoff + 32 * len(segments)
    for offset, _vaddr, filesz, _memsz, _flags in segments:
        size = max(size, offset + filesz)
    image = bytearray(size)
    ident = b"\x7fELF" + bytes([1, data_encoding, 1, 0]) + bytes(8)
    image[:52] = ident + struct.pack(
        ">HHIIIIIHHHHHH", e_type, machine, 1, entry, phoff, 0, 0,
        52, 32, len(segments), 0, 0, 0)
    for i, (offset, vaddr, filesz, memsz, flags) in enumerate(segments):
        image[phoff + 32 * i:phoff + 32 * (i + 1)] = struct.pack(
            ">IIIIIIII", 1, offset, vaddr, vaddr, filesz, memsz,
            flags, 4)
        body = CODE if i == 0 else DATA
        payload = (body + bytes(filesz))[:filesz]
        image[offset:offset + filesz] = payload
    return bytes(image)


def ppu_elf(inner):
    """ELF64 PowerPC executable with inner in a segment and .rodata."""
    inner_offset = 0x200
    shstr = b"\x00.rodata\x00.shstrtab\x00"
    shstr_offset = inner_offset + len(inner)
    shoff = (shstr_offset + len(shstr) + 7) & ~7
    total = shoff + 3 * 64
    image = bytearray(total)
    ident = b"\x7fELF" + bytes([2, 2, 1, 0]) + bytes(8)
    image[:64] = ident + struct.pack(
        ">HHIQQQIHHHHHH", 2, 21, 1, 0x10000, 64, shoff, 0,
        64, 56, 1, 64, 3, 2)
    image[64:120] = struct.pack(
        ">IIQQQQQQ", 1, 5, 0, 0x10000, 0x10000, total, total, 0x1000)
    image[inner_offset:inner_offset + len(inner)] = inner
    image[shstr_offset:shstr_offset + len(shstr)] = shstr

    def section(index, name, s_type, flags, addr, offset, size,
                align):
        image[shoff + 64 * index:shoff + 64 * (index + 1)] = \
            struct.pack(">IIQQQQIIQQ", name, s_type, flags, addr,
                        offset, size, 0, 0, align, 0)

    section(1, 1, 1, 2, 0x10000 + inner_offset, inner_offset,
            len(inner), 16)
    section(2, 9, 3, 0, 0, shstr_offset, len(shstr), 1)
    return bytes(image)


class SpuImageTests(unittest.TestCase):
    def test_valid_image_extracted_lifted_and_run(self):
        inner = spu_elf()
        result = extract_spu_images(ppu_elf(inner))
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.images), 1)
        image = result.images[0]
        self.assertEqual(image.offset, 0x200)
        self.assertEqual(image.size, len(inner))
        self.assertEqual(image.entry, 0)
        self.assertEqual(image.data, inner)
        # Found in both the load segment and .rodata, reported once.
        self.assertEqual(len(image.sources), 2)
        store = local_store_image(image, 256)
        self.assertEqual(len(store), 256)
        self.assertEqual(store[:len(CODE)], CODE)
        self.assertEqual(store[64:80], DATA)
        self.assertEqual(store[80:96], bytes(16))  # memsz tail zero
        source = lift_image(image, "spu_entry")
        self.assertIn("void spu_entry", source)
        main = f"""
#include <cstdint>
#include <cstdio>
#include "spu/spu_dma.hpp"
#include "spu/spu_state.hpp"
namespace lbp3::spu {{
void spu_entry(SpuState&, LocalStore&, SpuMfc* = nullptr);
}}
int main() {{
    lbp3::LocalStore store(256);
    unsigned char bytes[] = {{{", ".join(str(b) for b in store)}}};
    for (int i = 0; i < 256; ++i) store.data(0)[i] = bytes[i];
    lbp3::SpuState s;
    s.reg[0][0] = {len(CODE)};
    lbp3::spu::spu_entry(s, store);
    for (int j = 0; j < 4; ++j)
        std::printf("r3_%d=%u\\n", j, s.reg[3][j]);
    std::printf("pc=%llu\\n", (unsigned long long)s.pc);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            gen = os.path.join(tmp, "lifted.cpp")
            main_path = os.path.join(tmp, "main.cpp")
            exe = os.path.join(tmp, "run")
            with open(gen, "w") as f:
                f.write(source)
            with open(main_path, "w") as f:
                f.write(main)
            subprocess.run(
                ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "engine"), gen, main_path,
                 "-o", exe],
                check=True, capture_output=True, text=True)
            out = subprocess.run([exe], check=True,
                                 capture_output=True, text=True).stdout
        for j in range(4):
            self.assertIn(f"r3_{j}=42", out)
        self.assertIn(f"pc={len(CODE)}", out)
        self.assertIn("trapped=0", out)

    def test_truncated_image_named_no_partial(self):
        # Segment claims far more file bytes than the outer file holds.
        inner = spu_elf(segments=[(84, 0, 10000, 10000, 5)])
        result = extract_spu_images(ppu_elf(inner[:112]))
        self.assertEqual(result.images, [])
        self.assertTrue(any("truncated" in e and "0x200" in e
                            for e in result.errors), result.errors)

    def test_image_exceeding_local_store_named(self):
        inner = spu_elf(segments=[(84, 0, len(CODE), 300000, 5)])
        result = extract_spu_images(ppu_elf(inner))
        self.assertEqual(result.images, [])
        self.assertTrue(any("local store" in e
                            for e in result.errors), result.errors)
        # The caller-chosen bound is honoured too.
        result = extract_spu_images(ppu_elf(spu_elf()),
                                    local_store_size=32)
        self.assertEqual(result.images, [])
        self.assertTrue(any("local store" in e
                            for e in result.errors), result.errors)

    def test_unsupported_shapes_named_not_guessed(self):
        for kwargs, reason in (
                ({"e_type": 1}, "ET_REL"),
                ({"data_encoding": 1}, "big-endian"),
                ({"machine": 21}, "EM_SPU")):
            result = extract_spu_images(ppu_elf(spu_elf(**kwargs)))
            self.assertEqual(result.images, [], kwargs)
            self.assertTrue(
                any("unsupported" in e and reason in e
                    for e in result.errors), (kwargs, result.errors))

    def test_no_embedded_image_is_empty_not_error(self):
        result = extract_spu_images(ppu_elf(bytes(64)))
        self.assertEqual(result.images, [])
        self.assertEqual(result.errors, [])

    def test_entry_outside_executable_segment_named(self):
        for kwargs in ({"entry": 0x8000},
                       {"segments": [(84, 0, len(CODE), len(CODE), 4)]}):
            result = extract_spu_images(ppu_elf(spu_elf(**kwargs)))
            self.assertEqual(result.images, [], kwargs)
            self.assertTrue(any("entry" in e
                                for e in result.errors),
                            (kwargs, result.errors))

    def test_overlapping_segments_named(self):
        inner = spu_elf(segments=[(84, 0, 28, 28, 5),
                                  (112, 16, 28, 28, 6)])
        result = extract_spu_images(ppu_elf(inner))
        self.assertEqual(result.images, [])
        self.assertTrue(any("overlap" in e
                            for e in result.errors), result.errors)


if __name__ == "__main__":
    unittest.main()
