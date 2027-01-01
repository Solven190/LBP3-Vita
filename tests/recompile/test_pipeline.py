"""Synthetic end-to-end pipeline: ELF to loaded image to lifted C++.

One synthetic program crosses every stage: segments load, SCE
relocations patch the data address, the call and a data pointer,
functions are discovered from the entry point, the lifted C++ is
built with -Werror and run through the dispatcher, and the result
is compared with the hand-computed reference. A failure at any
stage stops the pipeline there, named by stage and reason, and no
later stage runs. No game data.
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

import pipeline  # noqa: E402

BASE = 0x10000
DATA = BASE + 0x1000
HELPER = 36

# main: save lr; r4 = data segment (HA/LO relocations); r3 = *r4;
#       r5 = *(r4 + 8) (ADDR32 pointer); r7 = *r5;
#       call helper (REL24 relocation); restore lr; return
# helper: r3 += 5; return
WORDS = [
    0x7CC802A6,  # mflr r6
    0x3C800000,  # addis r4, 0, 0   (field patched HA)
    0x38840000,  # addi r4, r4, 0   (field patched LO)
    0x80640000,  # lwz r3, 0(r4)
    0x80A40008,  # lwz r5, 8(r4)
    0x80E50000,  # lwz r7, 0(r5)
    0x48000001,  # bl 0             (displacement patched REL24)
    0x7CC803A6,  # mtlr r6
    0x4E800020,  # blr
    0x38630005,  # helper: addi r3, r3, 5
    0x4E800020,  # blr
]

RELOCATIONS = [
    (6, 6, 0, 1, 0),        # ADDR16_HA into addis field
    (10, 4, 0, 1, 0),       # ADDR16_LO into addi field
    (24, 10, 0, 0, HELPER),  # REL24 to helper
    (8, 1, 1, 1, 0),        # ADDR32 pointer in data segment
]


def build(relocations=RELOCATIONS, words=WORDS, entry=0):
    data = bytearray(0x3000)
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 2
    data[6] = 1
    struct.pack_into(">HHIQQQIHHHHHH", data, 16,
                     2, 21, 1, entry, 64, 0, 0, 64, 56, 3, 64, 0, 0)
    # Segment 0: code.
    struct.pack_into(">IIQQQQQQ", data, 64,
                     1, 5, 0x1000, 0, 0, 0x40, 0x40, 0x1000)
    # Segment 1: data the relocations point into.
    struct.pack_into(">IIQQQQQQ", data, 64 + 56,
                     1, 6, 0x2000, 0x1000, 0x1000, 0x10, 0x10, 0x1000)
    # SCE PPU relocation table.
    struct.pack_into(">IIQQQQQQ", data, 64 + 112,
                     0x700000A4, 4, 0x2800, 0x2800, 0x2800,
                     len(relocations) * 24, len(relocations) * 24, 8)
    for i, word in enumerate(words):
        struct.pack_into(">I", data, 0x1000 + 4 * i, word)
    for i in range(len(words), 16):
        struct.pack_into(">I", data, 0x1000 + 4 * i, 0x60000000)  # nop
    struct.pack_into(">I", data, 0x2000, 37)
    for i, (offset, r_type, patched, symbol, addend) in \
            enumerate(relocations):
        r_sym = (symbol << 8) | patched
        struct.pack_into(">QQq", data, 0x2800 + i * 24,
                         offset, (r_sym << 32) | r_type, addend)
    return bytes(data)


def run_generated(result):
    image = ", ".join(f"0x{byte:02x}" for byte in result["image"])
    main = f"""
#include <cstdio>
#include "guest/ppu_state.hpp"
namespace lbp3::guest {{ void dispatch(PpuState&, GuestMemory&,
                                       std::uint64_t); }}
int main() {{
    lbp3::GuestMemory memory({BASE + len(result["image"])});
    const std::uint8_t image[] = {{{image}}};
    std::uint8_t* p = memory.data({BASE});
    for (std::size_t i = 0; i < sizeof(image); ++i) p[i] = image[i];
    lbp3::PpuState s;
    s.pc = 0x{result["entry"]:x};
    s.lr = 0;
    lbp3::guest::dispatch(s, memory, 100000);
    for (int i = 0; i < 8; ++i) std::printf("gpr%d=%llu\\n", i,
        (unsigned long long)s.gpr[i]);
    std::printf("pc=%llu lr=%llu trapped=%d trap_reason=%s\\n",
        (unsigned long long)s.pc, (unsigned long long)s.lr,
        s.trapped ? 1 : 0, s.trap_reason);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "program.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(result["source"])
        with open(main_path, "w") as f:
            f.write(main)
        engine = os.path.join(ROOT, "engine")
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             "-I", engine, gen, main_path,
             os.path.join(engine, "guest", "guest_memory.cpp"),
             "-o", exe], check=True, capture_output=True, text=True)
        out = subprocess.run([exe], check=True, capture_output=True,
                             text=True).stdout
    values = {}
    for line in out.splitlines()[:-1]:
        key, _, value = line.partition("=")
        values[key] = int(value)
    return values, out.splitlines()[-1]


class PipelineTests(unittest.TestCase):
    def test_elf_to_execution_matches_reference(self):
        result = pipeline.run_pipeline(build(), capacity=0x2000, base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertEqual(result["entry"], BASE)
        self.assertEqual(result["applied"], 4)
        self.assertEqual(result["functions"],
                         [(BASE, BASE + HELPER),
                          (BASE + HELPER, BASE + HELPER + 8)])
        self.assertIn(BASE + 28, result["chunks"])  # call resume site

        gpr, tail = run_generated(result)
        # Reference, computed by hand: r3 = 37 + 5, r4 and the
        # relocated pointer r5 name the data segment, r7 = 37.
        self.assertEqual(gpr["gpr3"], 42)
        self.assertEqual(gpr["gpr4"], DATA)
        self.assertEqual(gpr["gpr5"], DATA)
        self.assertEqual(gpr["gpr7"], 37)
        self.assertIn("pc=0 lr=0 trapped=0", tail)

    def test_opd_entry_descriptor_resolves_code_and_toc(self):
        # PPC64 ELFv1 entry points at a descriptor in data:
        # {code, toc, env}. Discovery starts at the code address
        # and the TOC is reported for the caller to load into r2.
        data = bytearray(build(relocations=RELOCATIONS[:3], entry=0x1000))
        struct.pack_into(">III", data, 0x2000, 0, 0x1000, 0)
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertEqual(result["entry"], BASE)
        self.assertEqual(result["toc"], DATA)
        self.assertTrue(result["entry_descriptor"])

    def test_invalid_opd_descriptor_stops_named(self):
        data = bytearray(build(relocations=RELOCATIONS[:3], entry=0x1000))
        struct.pack_into(">III", data, 0x2000, 0x9000, 0x1000, 0)
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=BASE)
        self.assertEqual(result["stage"], "load")
        self.assertIsNone(result["source"])
        self.assertTrue(any("descriptor" in e for e in result["errors"]))

    def test_unknown_relocation_stops_at_load(self):
        relocations = RELOCATIONS + [(0x30, 999, 0, 1, 0)]
        result = pipeline.run_pipeline(build(relocations),
                                       capacity=0x2000, base=BASE)
        self.assertEqual(result["stage"], "load")
        self.assertIsNone(result["image"])
        self.assertIsNone(result["source"])
        self.assertTrue(any("999" in e and "unsupported" in e
                            for e in result["errors"]))

    def test_unknown_instruction_stops_at_discovery(self):
        words = list(WORDS)
        words[9] = 0x00000000  # helper body
        result = pipeline.run_pipeline(build(words=words),
                                       capacity=0x2000, base=BASE)
        self.assertEqual(result["stage"], "discover")
        self.assertIsNotNone(result["image"])  # load stage passed
        self.assertIsNone(result["source"])    # lift never ran
        self.assertTrue(any("unknown instruction" in e
                            and f"0x{BASE + HELPER:08x}" in e
                            for e in result["errors"]))

    def test_entry_outside_image_stops_at_load(self):
        result = pipeline.run_pipeline(build(entry=0x9000),
                                       capacity=0x2000, base=BASE)
        self.assertEqual(result["stage"], "load")
        self.assertIsNone(result["source"])
        self.assertTrue(any("entry" in e for e in result["errors"]))

    def test_self_container_stops_at_load(self):
        result = pipeline.run_pipeline(b"SCE\x00" + bytes(64),
                                       capacity=0x2000, base=BASE)
        self.assertEqual(result["stage"], "load")
        self.assertIsNone(result["source"])
        self.assertTrue(any("SELF" in e for e in result["errors"]))

    def test_cli_writes_source_only_on_success(self):
        script = os.path.join(ROOT, "tools", "recompile", "pipeline.py")
        with tempfile.TemporaryDirectory() as tmp:
            elf = os.path.join(tmp, "game.elf")
            out = os.path.join(tmp, "program.cpp")
            with open(elf, "wb") as f:
                f.write(build())
            run = subprocess.run(
                [sys.executable, script, elf, out,
                 "--capacity", "8192", "--base", str(BASE)],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            with open(out) as f:
                self.assertIn("void dispatch", f.read())

            with open(elf, "wb") as f:
                f.write(build(RELOCATIONS + [(0x30, 999, 0, 1, 0)]))
            os.remove(out)
            run = subprocess.run(
                [sys.executable, script, elf, out,
                 "--capacity", "8192", "--base", str(BASE)],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("load", run.stderr)
            self.assertIn("999", run.stderr)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
