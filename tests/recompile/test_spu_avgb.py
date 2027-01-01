"""Synthetic SPU byte arithmetic tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
avgb averages each byte pair as (ra + rb + 1) >> 1 without loss
of precision, absdb takes the unsigned absolute byte difference,
and sumb sums the four bytes of each word into halfwords: the rb
sum in the left halfword of each word, the ra sum in the right.
Encodings and semantics are from the public SPU ISA specification
(v1.2, Average Bytes / Absolute Differences of Bytes / Sum Bytes
into Halfwords). No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, run_generated  # noqa: E402


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def avgb(rt, ra, rb):
    return rr(0x0D3, rt, ra, rb)


def absdb(rt, ra, rb):
    return rr(0x053, rt, ra, rb)


def sumb(rt, ra, rb):
    return rr(0x253, rt, ra, rb)


def bytes_of(lanes):
    out = []
    for lane in lanes:
        out += [(lane >> shift) & 0xFF for shift in (24, 16, 8, 0)]
    return out


def lanes_of(byte_list):
    return [byte_list[4 * i] << 24 | byte_list[4 * i + 1] << 16
            | byte_list[4 * i + 2] << 8 | byte_list[4 * i + 3]
            for i in range(4)]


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
        if m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        a = bytes_of(reg[o["ra"]])
        b = bytes_of(reg[o["rb"]])
        if m == "avgb":
            out = lanes_of([(x + y + 1) >> 1 for x, y in zip(a, b)])
        elif m == "absdb":
            out = lanes_of([abs(y - x) for x, y in zip(a, b)])
        elif m == "sumb":
            out = []
            for i in range(4):
                out.append(sum(b[4 * i:4 * i + 4]) << 16
                           | sum(a[4 * i:4 * i + 4]))
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuByteArithmeticTests(unittest.TestCase):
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
        for word, mnemonic in ((avgb(1, 2, 3), "avgb"),
                               (absdb(1, 2, 3), "absdb"),
                               (sumb(1, 2, 3), "sumb")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
        # Neighbours stay unknown, named by address and word:
        # orx, the double-precision compare beside fcgt, and the would-be byte add.
        for word in (rr(0x1F0, 1, 2, 3), rr(0x2C3, 1, 2, 3),
                     rr(0x0D0, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_average_and_difference_boundaries(self):
        # Rounding edges: (0,0)->0, (0,1)->1, (255,255)->255,
        # (255,0)->128, (254,255)->255, (128,127)->128; and
        # absolute differences across the sign bit both ways.
        reg = [[0] * 4 for _ in range(16)]
        reg[2] = [0x0001FFFE, 0xFF00807F, 0x01020304, 0xFEFDFCFB]
        reg[3] = [0x0000FFFF, 0x00FF7F80, 0xFFFEFDFC, 0x01020304]
        words = [avgb(4, 2, 3), absdb(5, 2, 3), absdb(6, 3, 2),
                 bi(0)]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 0x0001FFFF)
        self.assertEqual(int(got["r5_1"], 16), 0xFFFF0101)
        # absdb is symmetric in its operands.
        for j in range(4):
            self.assertEqual(got[f"r5_{j}"], got[f"r6_{j}"])

    def test_sum_placement_and_aliasing(self):
        # rb sums land in left halfwords, ra sums in right ones;
        # distinct sums per word catch a swapped placement, the
        # all-255 word gives the maximum sum 1020, and rt may
        # alias either source.
        reg = [[0] * 4 for _ in range(16)]
        reg[2] = [0x01020304, 0xFFFFFFFF, 0x00000000, 0x80402010]
        reg[3] = [0x05060708, 0x00000001, 0xFF000000, 0x01010101]
        words = [sumb(4, 2, 3), sumb(2, 2, 3), avgb(3, 3, 2),
                 absdb(2, 2, 2), bi(0)]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), (26 << 16) | 10)
        self.assertEqual(int(got["r4_1"], 16), (1 << 16) | 1020)
        self.assertEqual(int(got["r4_2"], 16), (255 << 16) | 0)


if __name__ == "__main__":
    unittest.main()
