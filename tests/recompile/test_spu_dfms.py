"""Synthetic SPU double fused subtract/negate tests.

Generated C++ is compiled with -Werror and compared slot by slot
against the independent exact-rational reference below on boundary
values. dfms/dfnms/dfnma are RR forms with rt also the addend
input: dfms = ra * rb - rt, dfnms negates the rounded dfms
result, and dfnma negates the rounded dfma result, with the
multiplication exact and rounded once, as documented; a QNaN
result of the negate forms has sign bit zero. Encodings and
semantics are from the public SPU ISA specification (v1.2,
Double Floating Multiply and Subtract / Negative Multiply and
Add / Negative Multiply and Subtract). Double precision is IEEE
754 on Cell; lifted arithmetic is host double and FPSCR
exception flags are not modelled. No game data.
"""
import math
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


def dfms(rt, ra, rb):
    return rr(0x35D, rt, ra, rb)


def dfnms(rt, ra, rb):
    return rr(0x35E, rt, ra, rb)


def dfnma(rt, ra, rb):
    return rr(0x35F, rt, ra, rb)


def words_of(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return [bits >> 32, bits & 0xFFFFFFFF]


def slots(pair):
    return words_of(pair[0]) + words_of(pair[1])


def reference(words, reg_bits):
    reg = [list(l) for l in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    nan_slots = set()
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
            number = struct.unpack("<d", struct.pack("<Q", bits))[0]
            return number, bits >> 63

        out = []
        for slot in range(2):
            a, a_sign = value(o["ra"], slot)
            b, b_sign = value(o["rb"], slot)
            c, c_sign = value(o["rt"], slot)
            if any(math.isnan(x) for x in (a, b, c)):
                # Payload propagation is host behaviour; only the
                # documented zero sign of a negate-form QNaN is
                # asserted, in compare() below.
                nan_slots.add((o["rt"], slot))
                out += [0x7FF80000, 0]
                continue
            a, b, c = Fraction(a), Fraction(b), Fraction(c)
            product_sign = bool(a_sign ^ b_sign)
            if m == "dfms":
                exact = a * b - c
                neg_zero = (a * b == 0 and c == 0
                            and product_sign and not c_sign)
            elif m == "dfnms":
                exact = -(a * b - c)
                neg_zero = not (a * b == 0 and c == 0
                                and product_sign and not c_sign)
            elif m == "dfnma":
                exact = -(a * b + c)
                neg_zero = not (a * b == 0 and c == 0
                                and product_sign and c_sign)
            else:
                raise AssertionError(f"reference lacks {m}")
            if exact == 0:
                out += [0x80000000 if neg_zero else 0, 0]
            else:
                out += words_of(float(exact))
        reg[o["rt"]] = out
        pc += 4
    return reg, pc, nan_slots


class SpuDfmsTests(unittest.TestCase):
    def compare(self, words, reg_values):
        want_reg, want_pc, nan_slots = reference(words, reg_values)
        got, out = run_generated(words, reg_values, bytes(64))
        for i in range(16):
            for j in range(4):
                if (i, j // 2) in nan_slots:
                    continue
                self.assertEqual(int(got[f"r{i}_{j}"], 16),
                                 want_reg[i][j], f"r{i} lane {j}")
        for reg_no, slot in nan_slots:
            hi = int(got[f"r{reg_no}_{2 * slot}"], 16)
            lo = int(got[f"r{reg_no}_{2 * slot + 1}"], 16)
            bits = (hi << 32) | lo
            number = struct.unpack("<d", struct.pack("<Q", bits))[0]
            self.assertTrue(math.isnan(number))
            self.assertEqual(bits >> 63, 0)
        self.assertIn("trapped=0", out)
        self.assertEqual(int(got["pc"], 16), want_pc)
        return got

    def test_decode_forms_and_unsupported_named(self):
        for word, mnemonic in ((dfms(1, 2, 3), "dfms"),
                               (dfnms(1, 2, 3), "dfnms"),
                               (dfnma(1, 2, 3), "dfnma")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
        # The neighbouring encoding below dfma stays unknown,
        # named by address and word.
        word = rr(0x35B, 1, 2, 3)
        with self.assertRaises(UnknownInstruction) as ctx:
            decode(word, BASE + 8)
        self.assertEqual(ctx.exception.address, BASE + 8)
        self.assertEqual(ctx.exception.word, word)

    def test_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Slot 0: plain values. Slot 1: exact cancellation of
        # large magnitudes, whose zero sign separates dfms (+0)
        # from its negation dfnms (-0).
        reg[2] = slots([1.5, 2.0 ** 500])
        reg[3] = slots([2.25, 2.0 ** 500])
        for target in (5, 6, 7):
            reg[target] = slots([0.5, 2.0 ** 1000])
        words = [dfms(5, 2, 3), dfnms(6, 2, 3), dfnma(7, 2, 3),
                 bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual([int(got["r5_0"], 16), int(got["r5_1"], 16)],
                         words_of(2.875))
        self.assertEqual([int(got["r5_2"], 16), int(got["r5_3"], 16)],
                         [0, 0])
        self.assertEqual([int(got["r6_0"], 16), int(got["r6_1"], 16)],
                         words_of(-2.875))
        self.assertEqual(int(got["r6_2"], 16), 0x80000000)
        self.assertEqual([int(got["r7_0"], 16), int(got["r7_1"], 16)],
                         words_of(-3.875))
        self.assertEqual([int(got["r7_2"], 16), int(got["r7_3"], 16)],
                         words_of(-(2.0 ** 1001)))

    def test_fused_exact_zero_signs_aliasing_nan(self):
        reg = [[0] * 4 for _ in range(16)]
        # Slot 0: exact-product proof, (1 + 2^-27)(1 - 2^-27) - 1
        # = -2^-54; a non-fused multiply rounds the product to 1
        # first and gives 0. Slot 1: signed zeros.
        reg[2] = slots([1 + 2 ** -27, -0.0])
        reg[3] = slots([1 - 2 ** -27, 5.0])
        for target in (5, 6, 7):
            reg[target] = slots([1.0, 0.0])
        reg[9] = slots([3.0, 2.0])
        reg[10] = slots([4.0, -1.0])
        # Negative QNaN source: negate forms must clear its sign.
        reg[11] = [0xFFF80000, 0] + words_of(1.0)
        reg[12] = slots([2.0, 3.0])
        reg[13] = slots([1.0, 1.0])
        reg[14] = slots([1.0, 1.0])
        words = [
            dfms(5, 2, 3),    # -2^-54, -0
            dfnms(6, 2, 3),   # +2^-54, +0
            dfnma(7, 2, 3),   # -2 (tie to even), -0
            dfms(9, 9, 3),    # aliased target/addend/source
            dfnma(10, 2, 10),  # aliased target/addend/other source
            dfnma(13, 11, 12),  # QNaN sign cleared, -(1*3 + 1)
            dfnms(14, 11, 12),  # QNaN sign cleared, -(1*3 - 1)
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual([int(got["r5_0"], 16), int(got["r5_1"], 16)],
                         words_of(-(2 ** -54)))
        self.assertEqual(int(got["r5_2"], 16), 0x80000000)
        self.assertEqual([int(got["r6_0"], 16), int(got["r6_1"], 16)],
                         words_of(2 ** -54))
        self.assertEqual(int(got["r6_2"], 16), 0)
        self.assertEqual([int(got["r7_0"], 16), int(got["r7_1"], 16)],
                         words_of(-2.0))
        self.assertEqual(int(got["r7_2"], 16), 0x80000000)


if __name__ == "__main__":
    unittest.main()
