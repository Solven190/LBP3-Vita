"""Synthetic function discovery and pc dispatch tests.

Generated C++ is compiled with -Werror and run, then compared
against a small reference interpreter below. No game data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from ppu_decode import decode  # noqa: E402
from ppu_dispatch import lift_program  # noqa: E402
from ppu_functions import DiscoveryError, discover_functions  # noqa: E402

BASE = 0x10000
MASK = (1 << 64) - 1


def d(op, rt, ra, imm):
    return (op << 26) | (rt << 21) | (ra << 16) | (imm & 0xFFFF)


def x(xo, rt, ra, rb):
    return (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)


def b_insn(offset, lk=0):
    return (18 << 26) | (offset & 0x03FFFFFC) | lk


def bc(bo, bi, offset):
    return (16 << 26) | (bo << 21) | (bi << 16) | (offset & 0xFFFC)


BLR = (19 << 26) | (20 << 21) | (16 << 1)
NOP = 0x60000000


def mtctr(rt):
    return (31 << 26) | (rt << 21) | (9 << 16) | (467 << 1)


def bcctr(lk=0):
    return (19 << 26) | (20 << 21) | (528 << 1) | lk


def mflr(rt):
    return (31 << 26) | (rt << 21) | (8 << 16) | (339 << 1)


def mtlr(rt):
    return (31 << 26) | (rt << 21) | (8 << 16) | (467 << 1)


def reference(words, entry, memory_image=False):
    """Execute until pc leaves the image; returns (gpr, pc, lr, ctr).

    With memory_image the image words also sit in guest memory at
    BASE, big-endian, as a mapped image would for table loads.
    """
    gpr = [0] * 32
    cr = [0] * 8
    if memory_image:
        memory = bytearray(BASE + 4 * len(words))
        for i, word in enumerate(words):
            memory[BASE + 4 * i:BASE + 4 * i + 4] = \
                word.to_bytes(4, "big")
    else:
        memory = bytearray(64)
    lr = ctr = 0
    pc = entry
    steps = 0
    while BASE <= pc < BASE + 4 * len(words):
        steps += 1
        assert steps < 10000, "reference loop runaway"
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic.rstrip("."), ins.ops
        nxt = pc + 4
        if m == "nop":
            pass
        elif m == "addi":
            gpr[o["rt"]] = ((gpr[o["ra"]] if o["ra"] else 0)
                            + o["si"]) & MASK
        elif m == "addis":
            gpr[o["rt"]] = ((gpr[o["ra"]] if o["ra"] else 0)
                            + (o["si"] << 16)) & MASK
        elif m == "add":
            gpr[o["rt"]] = (gpr[o["ra"]] + gpr[o["rb"]]) & MASK
        elif m == "cmpi":
            value = gpr[o["ra"]] if o.get("l") else gpr[o["ra"]] & 0xFFFFFFFF
            signed = value - (1 << 64) if value >> 63 else value
            cr[o["bf"]] = ((signed > o["si"]) - (signed < o["si"]))
        elif m == "cmpli":
            value = gpr[o["ra"]] if o.get("l") else \
                gpr[o["ra"]] & 0xFFFFFFFF
            cr[o["bf"]] = ((value > o["ui"]) - (value < o["ui"]))
        elif m == "mulli":
            signed = gpr[o["ra"]] - (1 << 64) if gpr[o["ra"]] >> 63 \
                else gpr[o["ra"]]
            gpr[o["rt"]] = (signed * o["si"]) & MASK
        elif m == "rlwinm":
            v = gpr[o["ra"]] & 0xFFFFFFFF
            sh = o["sh"]
            v = ((v << sh) | (v >> ((32 - sh) & 31))) & 0xFFFFFFFF
            mask = 0
            for bit in range(32):
                if o["mb"] <= o["me"]:
                    inside = o["mb"] <= bit <= o["me"]
                else:
                    inside = bit >= o["mb"] or bit <= o["me"]
                if inside:
                    mask |= 1 << (31 - bit)
            gpr[o["rt"]] = v & mask
            if ins.mnemonic.endswith("."):
                signed = gpr[o["rt"]] - (1 << 32) \
                    if gpr[o["rt"]] >> 31 else gpr[o["rt"]]
                cr[0] = (signed > 0) - (signed < 0)
        elif m == "lwzx":
            ea = (gpr[o["ra"]] if o["ra"] else 0) + gpr[o["rb"]]
            gpr[o["rt"]] = int.from_bytes(memory[ea:ea + 4], "big")
        elif m in ("std", "ld"):
            ea = (gpr[o["ra"]] if o["ra"] else 0) + o["ds"]
            if m == "std":
                memory[ea:ea + 8] = gpr[o["rt"]].to_bytes(8, "big")
            else:
                gpr[o["rt"]] = int.from_bytes(memory[ea:ea + 8], "big")
        elif m == "mtctr":
            ctr = gpr[o["rt"]]
        elif m == "mflr":
            gpr[o["rt"]] = lr
        elif m == "mtlr":
            lr = gpr[o["rt"]]
        elif m in ("b", "bl", "bc", "blr", "bclr", "bcctr"):
            taken = True
            if m in ("bc", "bclr", "bcctr"):
                bo, bi = o["bo"], o["bi"]
                if not bo & 4:
                    ctr = (ctr - 1) & MASK
                ctr_ok = bool(bo & 4) or ((ctr != 0) != bool(bo & 2))
                bit = (cr[bi // 4] < 0, cr[bi // 4] > 0,
                       cr[bi // 4] == 0, False)[bi % 4]
                cond_ok = bool(bo & 16) or (bit if bo & 8 else not bit)
                taken = ctr_ok and cond_ok
            if taken:
                nxt = o["li"] if m in ("b", "bl", "bc") else \
                    ctr if m == "bcctr" else lr
                if o.get("lk"):
                    lr = pc + 4
        else:
            raise AssertionError(f"reference lacks {m}")
        pc = nxt
    return gpr, pc, lr, ctr


def run_generated(words, entry, known_entries=(), memory_image=False):
    source = lift_program(words, BASE, [entry, *known_entries])
    capacity = BASE + 4 * len(words) if memory_image else 64
    preload = ""
    if memory_image:
        values = ", ".join(f"0x{word:08x}u" for word in words)
        preload = f"""
    const std::uint32_t image[] = {{{values}}};
    for (std::size_t i = 0; i < sizeof(image) / sizeof(image[0]); ++i) {{
        std::uint8_t* p = memory.data({BASE} + 4 * i);
        p[0] = image[i] >> 24; p[1] = image[i] >> 16;
        p[2] = image[i] >> 8; p[3] = image[i];
    }}"""
    main = f"""
#include <cstdio>
#include "guest/ppu_state.hpp"
namespace lbp3::guest {{ void dispatch(PpuState&, GuestMemory&,
                                       std::uint64_t); }}
int main() {{
    lbp3::GuestMemory memory({capacity});{preload}
    lbp3::PpuState s;
    s.pc = 0x{entry:x};
    s.lr = 0;
    lbp3::guest::dispatch(s, memory, 100000);
    for (int i = 0; i < 8; ++i) std::printf("gpr%d=%llu\\n", i,
        (unsigned long long)s.gpr[i]);
    std::printf("pc=%llu lr=%llu ctr=%llu trapped=%d "
                "trap_address=%llu trap_reason=%s\\n",
        (unsigned long long)s.pc, (unsigned long long)s.lr,
        (unsigned long long)s.ctr, s.trapped ? 1 : 0,
        (unsigned long long)s.trap_address, s.trap_reason);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "program.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(source)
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
    result = {}
    for line in out.splitlines()[:-1]:
        key, _, value = line.partition("=")
        result[key] = value
    return result, out.splitlines()[-1]


# main: save lr; r3 = 40; call helper; r3 += 2; restore lr; return
# helper: r4 = 2; r3 += r4; return
CALL_WORDS = [
    mflr(6),
    d(14, 3, 0, 40),
    b_insn(16, lk=1),
    d(14, 3, 3, 2),
    mtlr(6),
    BLR,
    d(14, 4, 0, 2),            # helper at BASE + 24
    x(266, 3, 3, 4),
    BLR,
]

# main: save lr; ctr = helper; call through ctr; r3 += 1; return
# helper: r3 = 41; return
INDIRECT_WORDS = [
    mflr(6),
    d(15, 5, 0, 1),            # r5 = 0x10000
    d(14, 5, 5, 36),           # r5 = helper
    mtctr(5),
    bcctr(lk=1),
    d(14, 3, 3, 1),
    mtlr(6),
    BLR,
    NOP,
    d(14, 3, 0, 41),           # helper at BASE + 36
    BLR,
]


class DiscoveryTests(unittest.TestCase):
    def test_boundaries_from_entry_and_call(self):
        program = discover_functions(CALL_WORDS, BASE, [BASE])
        self.assertEqual(
            [(f.start, f.end) for f in program.functions],
            [(BASE, BASE + 24), (BASE + 24, BASE + 36)])
        self.assertIn("entry point", program.functions[0].evidence)
        self.assertTrue(any("call from" in e
                            for e in program.functions[1].evidence))
        # Resume site after the call is a dispatch chunk.
        self.assertIn(BASE + 12, program.chunks)

    def test_internal_label_is_not_a_function(self):
        words = [
            d(14, 3, 0, 0),
            d(14, 3, 3, 1),        # loop label
            bc(20, 0, -4),         # unconditional-ish bc back? bo=20
            BLR,
        ]
        # bo=20 with bc still branches always in this decoder's terms;
        # discovery only needs the label recorded inside one function.
        program = discover_functions(words, BASE, [BASE])
        self.assertEqual(len(program.functions), 1)
        self.assertIn(BASE + 4, program.functions[0].labels)
        self.assertIn(BASE + 4, program.chunks)

    def test_out_of_range_and_misaligned_are_named(self):
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions([b_insn(0x1000, lk=1), BLR], BASE, [BASE])
        self.assertEqual(ctx.exception.address, BASE)
        self.assertIn(f"0x{BASE + 0x1000:08x}", str(ctx.exception))
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions(CALL_WORDS, BASE, [BASE + 2])
        self.assertIn("not 4-aligned", str(ctx.exception))
        with self.assertRaises(DiscoveryError):
            discover_functions(CALL_WORDS, BASE, [BASE - 4])

    def test_unknown_and_fall_off_end_are_named(self):
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions([0xFFFFFFFF, BLR], BASE, [BASE])
        self.assertIn("unknown instruction", str(ctx.exception))
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions([d(14, 3, 0, 1)], BASE, [BASE])
        self.assertIn("falls off", str(ctx.exception))


class DispatchTests(unittest.TestCase):
    def compare(self, words, known_entries=()):
        want_gpr, want_pc, want_lr, want_ctr = reference(words, BASE)
        got, tail = run_generated(words, BASE, known_entries)
        for i in range(8):
            self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i], f"gpr{i}")
        self.assertIn(f"pc={want_pc} lr={want_lr} ctr={want_ctr} "
                      "trapped=0", tail)

    def test_two_functions_call_and_return(self):
        self.compare(CALL_WORDS)
        got, _ = run_generated(CALL_WORDS, BASE)
        self.assertEqual(int(got["gpr3"]), 44)

    def test_indirect_call_through_ctr(self):
        # The indirect target is known only as an entry point, as an
        # exported function would be; discovery never guesses it.
        self.compare(INDIRECT_WORDS, known_entries=[BASE + 36])
        got, _ = run_generated(INDIRECT_WORDS, BASE, [BASE + 36])
        self.assertEqual(int(got["gpr3"]), 42)

    def test_unknown_pc_is_named_trap(self):
        # Indirect branch to an in-image address no evidence discovered.
        words = [
            d(15, 5, 0, 1),
            d(14, 5, 5, 32),
            mtctr(5),
            bcctr(),
            BLR,
            NOP, NOP, NOP,
            NOP,               # BASE + 32, never discovered
            BLR,
        ]
        _, tail = run_generated(words, BASE)
        self.assertIn("trapped=1", tail)
        self.assertIn(f"trap_address={BASE + 32}", tail)
        self.assertIn("trap_reason=unknown_pc", tail)


if __name__ == "__main__":
    unittest.main()
