"""Synthetic SPU integer/logic/shift/compare/select tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Encodings and semantics are from the public SPU instruction
formats and assembly specification. No game data.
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


def ri7(op, rt, ra, imm):
    return (op << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def rrr(op, rt, ra, rb, rc):
    return (op << 28) | (rc << 21) | (rb << 14) | (ra << 7) | rt


def and_(rt, ra, rb):
    return rr(0x0C1, rt, ra, rb)


def xor(rt, ra, rb):
    return rr(0x241, rt, ra, rb)


def nand(rt, ra, rb):
    return rr(0x0C9, rt, ra, rb)


def nor(rt, ra, rb):
    return rr(0x049, rt, ra, rb)


def andi(rt, ra, imm):
    return ri10(0x14, rt, ra, imm)


def xori(rt, ra, imm):
    return ri10(0x44, rt, ra, imm)


def shl(rt, ra, rb):
    return rr(0x05B, rt, ra, rb)


def rot(rt, ra, rb):
    return rr(0x058, rt, ra, rb)


def shli(rt, ra, imm):
    return ri7(0x07B, rt, ra, imm)


def roti(rt, ra, imm):
    return ri7(0x078, rt, ra, imm)


def ceq(rt, ra, rb):
    return rr(0x3C0, rt, ra, rb)


def cgt(rt, ra, rb):
    return rr(0x240, rt, ra, rb)


def ceqi(rt, ra, imm):
    return ri10(0x7C, rt, ra, imm)


def cgti(rt, ra, imm):
    return ri10(0x4C, rt, ra, imm)


def selb(rt, ra, rb, rc):
    return rrr(0x08, rt, ra, rb, rc)


def signed(value):
    return value - (1 << 32) if value >> 31 else value


def rotl(value, count):
    count &= 31
    return ((value << count) | (value >> (32 - count))) & MASK \
        if count else value


def reference(words, reg_bits):
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        nxt = pc + 4
        a = reg[o["ra"]] if "ra" in o else None
        b = reg[o["rb"]] if "rb" in o else None
        imm = o.get("imm", 0) & MASK
        if m == "and":
            out = [x & y for x, y in zip(a, b)]
        elif m == "xor":
            out = [x ^ y for x, y in zip(a, b)]
        elif m == "nand":
            out = [~(x & y) & MASK for x, y in zip(a, b)]
        elif m == "nor":
            out = [~(x | y) & MASK for x, y in zip(a, b)]
        elif m == "andi":
            out = [x & imm for x in a]
        elif m == "xori":
            out = [x ^ imm for x in a]
        elif m == "shl":
            out = [(x << (y & 63)) & MASK if (y & 63) < 32 else 0
                   for x, y in zip(a, b)]
        elif m == "rot":
            out = [rotl(x, y) for x, y in zip(a, b)]
        elif m == "shli":
            count = o["imm"] & 63
            out = [(x << count) & MASK if count < 32 else 0
                   for x in a]
        elif m == "roti":
            out = [rotl(x, o["imm"]) for x in a]
        elif m == "ceq":
            out = [MASK if x == y else 0 for x, y in zip(a, b)]
        elif m == "cgt":
            out = [MASK if signed(x) > signed(y) else 0
                   for x, y in zip(a, b)]
        elif m == "ceqi":
            out = [MASK if x == imm else 0 for x in a]
        elif m == "cgti":
            out = [MASK if signed(x) > signed(imm) else 0
                   for x in a]
        elif m == "selb":
            c = reg[o["rc"]]
            out = [(x & ~z & MASK) | (y & z)
                   for x, y, z in zip(a, b, c)]
        elif m == "bi":
            nxt = reg[o["ra"]][0] & ~3
            pc = nxt
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuIntTests(unittest.TestCase):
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
            (and_(1, 2, 3), "and"), (xor(1, 2, 3), "xor"),
            (nand(1, 2, 3), "nand"), (nor(1, 2, 3), "nor"),
            (andi(1, 2, -1), "andi"), (xori(1, 2, 5), "xori"),
            (shl(1, 2, 3), "shl"), (rot(1, 2, 3), "rot"),
            (shli(1, 2, 63), "shli"), (roti(1, 2, -4), "roti"),
            (ceq(1, 2, 3), "ceq"), (cgt(1, 2, 3), "cgt"),
            (ceqi(1, 2, -512), "ceqi"), (cgti(1, 2, 511), "cgti"),
            (selb(1, 2, 3, 4), "selb"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(roti(1, 2, -4), BASE).ops["imm"], -4)
        self.assertEqual(decode(shli(1, 2, 63), BASE).ops["imm"], 63)
        self.assertEqual(decode(selb(1, 2, 3, 4), BASE).ops["rc"], 4)
        # Adjacent forms stay unknown, named by address and word:
        # the would-be byte add (no such instruction),
        # fma (RRR), and an all-ones word.
        for word in (rr(0x0D0, 1, 2, 3), rrr(0x0D, 1, 2, 3, 4),
                     0xFFFFFFFF):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_logic_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xFFFFFFFF, 0xAAAAAAAA, 0, 0x12345678]
        reg[2] = [0x0F0F0F0F, 0x55555555, 0xFFFFFFFF, 0x12345678]
        words = [
            and_(3, 1, 2), xor(4, 1, 2), nand(5, 1, 2),
            nor(6, 1, 2), andi(7, 1, -256), xori(8, 1, -1),
            andi(9, 2, 511), xori(10, 2, -512),
            and_(1, 1, 2),        # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r5_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r6_2"], 16), 0)
        self.assertEqual(int(got["r8_3"], 16), 0xEDCBA987)

    def test_shift_rotate_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x80000001, 1, 0xFFFFFFFF, 0x12345678]
        reg[2] = [0, 31, 32, 63]          # shift counts per lane
        reg[3] = [1, 31, 32, 0xFFFFFFE1]  # rotate counts, low 5 bits
        words = [
            shl(4, 1, 2),         # counts 32 and 63 give zero
            rot(5, 1, 3),
            shli(6, 1, 31),
            shli(7, 1, 32),       # u6 count past the word: zero
            shli(8, 1, 0),
            roti(9, 1, -4),       # rotate right by 4
            roti(10, 1, 32),      # full turn
            roti(11, 1, -64),
            shl(2, 1, 2),         # aliased count register
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_1"], 16), 0x80000000)
        self.assertEqual(int(got["r4_2"], 16), 0)
        self.assertEqual(int(got["r4_3"], 16), 0)
        self.assertEqual(int(got["r5_0"], 16), 0x00000003)
        self.assertEqual(int(got["r9_3"], 16), 0x81234567)
        self.assertEqual(int(got["r10_3"], 16), 0x12345678)

    def test_compare_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 5]
        reg[2] = [0x80000000, 0x7FFFFFFF, 0, 5]
        words = [
            ceq(3, 1, 2), cgt(4, 1, 2),   # signed: lane 0 true,
            ceqi(5, 1, -1),               # lane 1 false
            ceqi(6, 1, 5),
            cgti(7, 1, -1),               # -1 greater than -1: false
            cgti(8, 1, 511),
            cgti(9, 1, -512),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_3"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r4_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r4_1"], 16), 0)
        self.assertEqual(int(got["r4_2"], 16), 0)
        self.assertEqual(int(got["r7_2"], 16), 0)
        self.assertEqual(int(got["r7_3"], 16), 0xFFFFFFFF)

    def test_select_bits_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xAAAAAAAA, 0x12345678, 0xFFFFFFFF, 0]
        reg[2] = [0x55555555, 0x9ABCDEF0, 0, 0xFFFFFFFF]
        reg[3] = [0xFF00FF00, 0x0F0F0F0F, 0, 0xFFFFFFFF]
        words = [
            selb(4, 1, 2, 3),
            selb(5, 1, 2, 1),     # mask is also a source
            selb(3, 1, 2, 3),     # aliased mask/target
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 0x55AA55AA)
        self.assertEqual(int(got["r4_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r4_3"], 16), 0xFFFFFFFF)


if __name__ == "__main__":
    unittest.main()
