"""Synthetic SPU double-precision arithmetic tests.

Generated C++ is compiled with -Werror and compared slot by slot
against the independent exact-rational reference below on boundary
values. dfa/dfs/dfm operate on the two doubleword slots (word
elements 0-1 and 2-3, element 0 the high word); dfma is RR form
with rt also the addend input: rt = ra * rb + rt, multiplication
exact and rounded once, as documented. Encodings and semantics are
from the public SPU ISA specification (v1.2, Double Floating Add /
Subtract / Multiply / Multiply and Add). Double precision is IEEE
754 on Cell; lifted arithmetic is host double and FPSCR exception
flags are not modelled. No game data.
"""
import os
import struct
import sys
import unittest
from fractions import Fraction

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, run_generated  # noqa: E402


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def dfa(rt, ra, rb):
    return rr(0x2CC, rt, ra, rb)


def dfs(rt, ra, rb):
    return rr(0x2CD, rt, ra, rb)


def dfm(rt, ra, rb):
    return rr(0x2CE, rt, ra, rb)


def dfma(rt, ra, rb):
    return rr(0x35C, rt, ra, rb)


def words_of(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return [bits >> 32, bits & 0xFFFFFFFF]


def slots(pair):
    return words_of(pair[0]) + words_of(pair[1])


def reference(words, reg_bits):
    reg = [list(l) for l in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        if m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue

        def value(reg_no, slot):
            bits = (reg[reg_no][2 * slot] << 32) | reg[reg_no][2 * slot + 1]
            return Fraction(struct.unpack(
                "<d", struct.pack("<Q", bits))[0]), bits >> 63

        out = []
        for slot in range(2):
            a, a_sign = value(o["ra"], slot)
            b, b_sign = value(o["rb"], slot)
            if m == "dfa":
                exact = a + b
                neg_zero = a == 0 and b == 0 and a_sign and b_sign
            elif m == "dfs":
                exact = a - b
                neg_zero = a == 0 and b == 0 and a_sign and not b_sign
            elif m == "dfm":
                exact = a * b
                neg_zero = bool(a_sign ^ b_sign)
            elif m == "dfma":
                c, c_sign = value(o["rt"], slot)
                exact = a * b + c
                neg_zero = (a * b == 0 and c == 0
                            and bool(a_sign ^ b_sign) and c_sign)
            else:
                raise AssertionError(f"reference lacks {m}")
            if exact == 0:
                out += [0x80000000 if neg_zero else 0, 0]
            else:
                out += words_of(float(exact))
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuDfTests(unittest.TestCase):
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
        for word, mnemonic in ((dfa(1, 2, 3), "dfa"),
                               (dfs(1, 2, 3), "dfs"),
                               (dfm(1, 2, 3), "dfm"),
                               (dfma(1, 2, 3), "dfma")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
        # Neighbours stay unknown, named by address and word: the
        # double fused subtract/negate forms beside dfma.
        for op in (0x35D, 0x35E, 0x35F):
            word = rr(op, 1, 2, 3)
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Slot 0: plain values. Slot 1: distinct values proving
        # the doubleword pairing, plus large magnitudes.
        reg[2] = slots([1.5, 2.0 ** 500])
        reg[3] = slots([2.25, 2.0 ** 500])
        reg[5] = slots([0.5, -(2.0 ** 1000)])
        words = [dfa(6, 2, 3), dfs(7, 2, 3), dfm(8, 2, 3),
                 dfma(5, 2, 3), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual([int(got["r6_0"], 16), int(got["r6_1"], 16)],
                         words_of(3.75))
        self.assertEqual([int(got["r7_0"], 16), int(got["r7_1"], 16)],
                         words_of(-0.75))
        self.assertEqual([int(got["r8_2"], 16), int(got["r8_3"], 16)],
                         words_of(2.0 ** 1000))
        # dfma slot 1: 2^1000 + (-2^1000) cancels exactly.
        self.assertEqual([int(got["r5_2"], 16), int(got["r5_3"], 16)],
                         [0, 0])

    def test_fused_exact_and_zero_signs_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        # Slot 0: exact-product proof, (1 + 2^-27)(1 - 2^-27) - 1
        # = -2^-54; a non-fused multiply rounds the product to 1
        # first and gives 0. Slot 1: signed zeros.
        reg[2] = slots([1 + 2 ** -27, -0.0])
        reg[3] = slots([1 - 2 ** -27, 5.0])
        reg[5] = slots([-1.0, -0.0])
        reg[9] = slots([3.0, 2.0])
        words = [
            dfma(5, 2, 3),   # -2^-54, -0
            dfa(6, 2, 3),    # 2, +5
            dfs(7, 2, 2),    # +0, +0 (x - x)
            dfm(8, 2, 3),    # 1 - 2^-54 rounds to 1, -0
            dfa(2, 2, 3),    # aliased target/source
            dfma(9, 9, 3),   # aliased target/addend/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual([int(got["r5_0"], 16), int(got["r5_1"], 16)],
                         words_of(-(2 ** -54)))
        self.assertEqual(int(got["r5_2"], 16), 0x80000000)
        self.assertEqual(int(got["r7_0"], 16), 0)
        self.assertEqual(int(got["r8_2"], 16), 0x80000000)


if __name__ == "__main__":
    unittest.main()
