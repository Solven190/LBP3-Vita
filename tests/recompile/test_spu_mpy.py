"""Synthetic SPU multiply-family tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Encodings and semantics are from the public SPU ISA specification
(multiply section): every form works on the 16-bit halves of each
word lane. No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, run_generated  # noqa: E402

MASK = 0xFFFFFFFF


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def mpya(rt, ra, rb, rc):
    # RRR multiply-and-add puts rt in the top field, rc at the
    # bottom: opcode, rt, rb, ra, rc.
    return (0x0C << 28) | (rt << 21) | (rb << 14) | (ra << 7) | rc


def mpy(rt, ra, rb):
    return rr(0x3C4, rt, ra, rb)


def mpyu(rt, ra, rb):
    return rr(0x3CC, rt, ra, rb)


def mpyh(rt, ra, rb):
    return rr(0x3C5, rt, ra, rb)


def mpys(rt, ra, rb):
    return rr(0x3C7, rt, ra, rb)


def mpyhh(rt, ra, rb):
    return rr(0x3C6, rt, ra, rb)


def mpyhha(rt, ra, rb):
    return rr(0x346, rt, ra, rb)


def mpyhhu(rt, ra, rb):
    return rr(0x3CE, rt, ra, rb)


def mpyhhau(rt, ra, rb):
    return rr(0x34E, rt, ra, rb)


def mpyi(rt, ra, imm):
    return ri10(0x74, rt, ra, imm)


def mpyui(rt, ra, imm):
    return ri10(0x75, rt, ra, imm)


def s16(value):
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def reference(words, reg_values):
    reg = [list(lanes) for lanes in reg_values]
    pc = BASE
    while True:
        instr = decode(words[(pc - BASE) // 4], pc)
        m, o = instr.mnemonic, instr.ops
        nxt = pc + 4
        if m == "bi":
            pc = reg[o["ra"]][0] & ~3
            break
        a = reg[o["ra"]]
        b = reg[o["rb"]] if "rb" in o else [0] * 4
        t = reg[o["rt"]]
        imm = o.get("imm", 0)
        if m == "mpy":
            out = [s16(x) * s16(y) & MASK for x, y in zip(a, b)]
        elif m == "mpyu":
            out = [(x & 0xFFFF) * (y & 0xFFFF) for x, y in zip(a, b)]
        elif m == "mpyi":
            out = [s16(x) * imm & MASK for x in a]
        elif m == "mpyui":
            out = [(x & 0xFFFF) * (imm & 0xFFFF) for x in a]
        elif m == "mpya":
            c = reg[o["rc"]]
            out = [(s16(x) * s16(y) + z) & MASK
                   for x, y, z in zip(a, b, c)]
        elif m == "mpyh":
            out = [(s16(x >> 16) * s16(y) << 16) & MASK
                   for x, y in zip(a, b)]
        elif m == "mpys":
            out = [s16((s16(x) * s16(y)) >> 16) & MASK
                   for x, y in zip(a, b)]
        elif m == "mpyhh":
            out = [s16(x >> 16) * s16(y >> 16) & MASK
                   for x, y in zip(a, b)]
        elif m == "mpyhha":
            out = [(s16(x >> 16) * s16(y >> 16) + z) & MASK
                   for x, y, z in zip(a, b, t)]
        elif m == "mpyhhu":
            out = [(x >> 16) * (y >> 16) for x, y in zip(a, b)]
        elif m == "mpyhhau":
            out = [((x >> 16) * (y >> 16) + z) & MASK
                   for x, y, z in zip(a, b, t)]
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuMpyTests(unittest.TestCase):
    def compare(self, words, reg_values):
        want_reg, want_pc = reference(words, reg_values)
        got, out = run_generated(words, reg_values, bytes(64))
        for i in range(16):
            for j in range(4):
                self.assertEqual(int(got[f"r{i}_{j}"], 16),
                                 want_reg[i][j], f"r{i} lane {j}")
        self.assertIn("trapped=0", out)
        self.assertEqual(int(got["pc"], 16), want_pc)
        return got

    def test_decode_forms_and_unsupported_named(self):
        cases = [
            (mpy(1, 2, 3), "mpy"), (mpyu(1, 2, 3), "mpyu"),
            (mpyh(1, 2, 3), "mpyh"), (mpys(1, 2, 3), "mpys"),
            (mpyhh(1, 2, 3), "mpyhh"),
            (mpyhha(1, 2, 3), "mpyhha"),
            (mpyhhu(1, 2, 3), "mpyhhu"),
            (mpyhhau(1, 2, 3), "mpyhhau"),
            (mpyi(1, 2, -512), "mpyi"),
            (mpyui(1, 2, 511), "mpyui"),
            (mpya(1, 2, 3, 4), "mpya"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        # mpya fields sit rotated against selb/shufb: rt on top,
        # rc at the bottom.
        ops = decode(mpya(5, 6, 7, 8), BASE).ops
        self.assertEqual(
            (ops["rt"], ops["ra"], ops["rb"], ops["rc"]),
            (5, 6, 7, 8))
        self.assertEqual(decode(mpyi(1, 2, -512), BASE).ops["imm"],
                         -512)
        # Adjacent RRR float forms stay unknown, named.
        for word in ((0x0D << 28) | 1, 0xFFFFFFFF):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_low_half_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Low halves: -32768, 32767, -1, 0; high halves differ so
        # a form reading the wrong half is caught.
        reg[1] = [0x11118000, 0x22227FFF, 0x3333FFFF, 0x44440000]
        reg[2] = [0x55558000, 0x66667FFF, 0x77770002, 0x8888FFFF]
        reg[3] = [1, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000]
        words = [
            mpy(4, 1, 2), mpyu(5, 1, 2),
            mpyi(6, 1, -512), mpyi(7, 2, 511),
            mpyui(8, 1, -1),      # imm sign-extends to 0xFFFF
            mpya(9, 1, 2, 3),
            mpy(1, 1, 2),         # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        # -32768 * -32768 and 32767 * 32767, exact.
        self.assertEqual(int(got["r4_0"], 16), 0x40000000)
        self.assertEqual(int(got["r4_1"], 16), 0x3FFF0001)
        self.assertEqual(int(got["r4_2"], 16), 0xFFFFFFFE)
        self.assertEqual(int(got["r5_0"], 16), 0x40000000)
        self.assertEqual(int(got["r5_2"], 16), 0x0001FFFE)

    def test_high_half_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x80001111, 0x7FFF2222, 0xFFFF3333, 0x00014444]
        reg[2] = [0x80005555, 0x7FFF6666, 0x00027777, 0xFFFF8888]
        reg[4] = [1, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000]
        reg[5] = [0xFFFFFFFF, 1, 0x80000000, 0x7FFFFFFF]
        words = [
            mpyh(6, 1, 2), mpys(7, 1, 2),
            mpyhh(8, 1, 2), mpyhhu(9, 1, 2),
            mpyhha(4, 1, 2),      # accumulates into rt itself
            mpyhhau(5, 1, 2),
            mpyhh(1, 1, 2),       # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r8_0"], 16), 0x40000000)
        self.assertEqual(int(got["r8_2"], 16), 0xFFFFFFFE)
        self.assertEqual(int(got["r9_2"], 16), 0x0001FFFE)
        # mpyh keeps only the low half of the product, shifted.
        self.assertEqual(int(got["r6_3"], 16), 0x88880000)


if __name__ == "__main__":
    unittest.main()
