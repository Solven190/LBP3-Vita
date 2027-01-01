"""Synthetic SPU single-precision fused multiply-add tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent exact-rational reference below on boundary
values. fma computes ra * rb + rc, fms ra * rb - rc, and fnms
rc - ra * rb, with the multiplication exact (fused, rounded once)
as documented. The RRR fields sit rotated against selb/shufb, as
with mpya: rt on top, then rb, ra, and rc at the bottom.
Encodings and semantics are from the public SPU ISA specification
(v1.2, Floating Multiply and Add / Floating Multiply and
Subtract / Floating Negative Multiply and Subtract).

Documented divergence, consistent with fa/fs/fm: SPU single
precision is not IEEE 754 (extended exponent range, saturation
to Smax, flush to zero below Smin), so lifted arithmetic is host
float and exact Cell results are not claimed. The boundary values
here stay inside the range where host and documented results
agree. No game data.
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


def rrr(op, rt, ra, rb, rc):
    # Rotated fields: rt on top, rc at the bottom.
    return (op << 28) | (rt << 21) | (rb << 14) | (ra << 7) | rc


def fma(rt, ra, rb, rc):
    return rrr(0x0E, rt, ra, rb, rc)


def fnms(rt, ra, rb, rc):
    return rrr(0x0D, rt, ra, rb, rc)


def fms(rt, ra, rb, rc):
    return rrr(0x0F, rt, ra, rb, rc)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def lanes(values):
    return [bits(v) for v in values]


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

        def value(reg_no, lane):
            return Fraction(struct.unpack(
                "<f", struct.pack("<I", reg[reg_no][lane]))[0])

        out = []
        for lane in range(4):
            a = value(o["ra"], lane)
            b = value(o["rb"], lane)
            c = value(o["rc"], lane)
            if m == "fma":
                exact = a * b + c
            elif m == "fms":
                exact = a * b - c
            elif m == "fnms":
                exact = c - a * b
            else:
                raise AssertionError(f"reference lacks {m}")
            if exact == 0:
                # Signed zero follows the host operation: a sum of
                # two negative zeros is negative, every other exact
                # zero here is positive.
                neg = (m == "fma" and a * b == 0 and c == 0
                       and (reg[o["ra"]][lane]
                            ^ reg[o["rb"]][lane]) >> 31
                       and reg[o["rc"]][lane] >> 31)
                out.append(0x80000000 if neg else 0)
            else:
                out.append(bits(float(exact)))
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuFmaTests(unittest.TestCase):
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
        for word, mnemonic in ((fma(1, 2, 3, 4), "fma"),
                               (fnms(1, 2, 3, 4), "fnms"),
                               (fms(1, 2, 3, 4), "fms")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            # Rotated fields: distinct register numbers prove rt
            # is read from the top and rc from the bottom, not
            # the selb/shufb layout.
            self.assertEqual(ins.ops,
                             {"rt": 1, "ra": 2, "rb": 3, "rc": 4})
        # Neighbours stay unknown, named by address and word: the
        # unused RRR encodings beside selb and shufb, and the
        # double-precision fused forms (dfma is RR, not RRR).
        for word in (rrr(0x09, 1, 2, 3, 4), rrr(0x0A, 1, 2, 3, 4),
                     (0x35C << 21) | (3 << 14) | (2 << 7) | 1):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_fused_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Lane 0: plain values. Lane 1: exact-product proof,
        # (1 + 2^-12)(1 - 2^-12) - 1 = -2^-24; a non-fused
        # multiply would round the product to 1 first and give 0.
        # Lane 2: negative operands. Lane 3: large cancellation.
        reg[2] = lanes([1.5, 1 + 2 ** -12, -2.5, 4096.0])
        reg[3] = lanes([2.0, 1 - 2 ** -12, 4.0, 4096.0])
        reg[4] = lanes([0.25, -1.0, 0.5, -16777216.0])
        words = [fma(5, 2, 3, 4), fms(6, 2, 3, 4),
                 fnms(7, 2, 3, 4), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), bits(3.25))
        self.assertEqual(int(got["r5_1"], 16), bits(-(2 ** -24)))
        self.assertEqual(int(got["r6_1"], 16), bits(2 - 2 ** -24))
        self.assertEqual(int(got["r7_1"], 16), bits(-2 + 2 ** -24))
        self.assertEqual(int(got["r5_3"], 16), 0)

    def test_zero_signs_and_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[2] = [0x80000000, 0, 0x80000000, bits(3.0)]
        reg[3] = lanes([5.0, 5.0, -5.0, 2.0])
        reg[4] = [0x80000000, 0, 0, bits(1.0)]
        words = [
            fma(5, 2, 3, 4),    # -0, +0, -0, 7
            fms(6, 2, 3, 4),    # +0, +0, +0, 5
            fnms(7, 2, 3, 4),   # +0, +0, +0, -5
            fma(2, 2, 3, 4),    # aliased target/source
            fnms(4, 2, 3, 4),   # aliased target/addend
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), 0x80000000)
        self.assertEqual(int(got["r6_0"], 16), 0)
        self.assertEqual(int(got["r7_3"], 16), bits(-5.0))


if __name__ == "__main__":
    unittest.main()
