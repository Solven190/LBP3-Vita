"""Synthetic SPU single-precision estimate tests.

frest/frsqest produce the documented base/step format (sign,
biased exponent, 13-bit base fraction, 10-bit step fraction);
fi interpolates base - step * Y, Y the low 19 bits of ra as a
fraction. Encodings and format are from the public SPU ISA
specification (v1.2, Floating Reciprocal Estimate, Floating
Reciprocal Absolute Square Root Estimate, Floating Interpolate).

Estimates are approximations by design, and exact Cell table
results are not claimed. The implementation documented in
spu_lift.py packs a step of zero and rounds the base to 13
fraction bits, so for inputs whose reciprocal (or reciprocal
square root) is in the normal single-precision range the
relative error of both the estimate word read as a float and
the fi result is at most 2**-14, inside the 12-bit precision
the specification describes after interpolation. Zero-exponent
inputs give the maximum sfp magnitude (the documented
divide-by-zero sequence result); results below 2**-126 flush
to signed zero. fi itself evaluates the documented equation
exactly in integer arithmetic and rounds to nearest even.
No game data.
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
from test_spu import BASE, bi, rr, run_generated  # noqa: E402


def frest(rt, ra):
    return rr(0x1B8, rt, ra, 0)


def frsqest(rt, ra):
    return rr(0x1B9, rt, ra, 0)


def fi(rt, ra, rb):
    return rr(0x3D4, rt, ra, rb)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def unpack(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def sfp_value(word):
    """Value of an sfp word, exponent 255 included, as a float."""
    sign = -1.0 if word >> 31 else 1.0
    exp = (word >> 23) & 0xFF
    frac = word & 0x7FFFFF
    if exp == 0:
        return math.copysign(0.0, sign)
    return sign * math.ldexp(1.0 + frac / 2 ** 23, exp - 127)


def reference_estimate(word, reciprocal):
    sign = (word >> 31) if reciprocal else 0
    exp = (word >> 23) & 0xFF
    frac = word & 0x7FFFFF
    if exp == 0:
        return (sign << 31) | 0x7FFFFFFF
    x = math.ldexp(1.0 + frac / 2 ** 23, exp - 127)
    target = 1.0 / x if reciprocal else 1.0 / math.sqrt(x)
    if target < 2.0 ** -126:
        return sign << 31
    mantissa, exponent = math.frexp(target)
    field = exponent - 1 + 127
    base = round((2.0 * mantissa - 1.0) * 8192)
    if base == 8192:
        base = 0
        field += 1
    return (sign << 31) | (field << 23) | (base << 10)


def reference_fi(a_word, b_word):
    sign = b_word >> 31
    exp = (b_word >> 23) & 0xFF
    base = (b_word >> 10) & 0x1FFF
    step = b_word & 0x3FF
    y = a_word & 0x7FFFF
    # Exact documented equation as a fraction, then round the
    # result to a 23-bit fraction, nearest even.
    value = Fraction((8192 + base) * 2 ** 19 - step * y, 2 ** 32)
    value *= Fraction(2) ** (exp - 127)
    if value == 0:
        return sign << 31
    field = value.numerator.bit_length() \
        - value.denominator.bit_length()
    # Normalise so 2**(field-127) <= value < 2**(field-126).
    while value < Fraction(2) ** (field - 127):
        field -= 1
    while value >= Fraction(2) ** (field - 126):
        field += 1
    if field < 1:
        return sign << 31
    scaled = value / Fraction(2) ** (field - 127) - 1
    frac = scaled * 2 ** 23
    whole = frac.numerator // frac.denominator
    rest = frac - whole
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2)
                                  and whole % 2):
        whole += 1
    if whole == 2 ** 23:
        whole = 0
        field += 1
    return (sign << 31) | (field << 23) | whole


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
        if m == "frest":
            out = [reference_estimate(w, True)
                   for w in reg[o["ra"]]]
        elif m == "frsqest":
            out = [reference_estimate(w, False)
                   for w in reg[o["ra"]]]
        elif m == "fi":
            out = [reference_fi(reg[o["ra"]][lane],
                                 reg[o["rb"]][lane])
                   for lane in range(4)]
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuEstimateTests(unittest.TestCase):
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

    def test_decode_forms_and_neighbours_unknown(self):
        for word, mnemonic, ops in (
                (frest(1, 2), "frest", {"rt": 1, "ra": 2}),
                (frsqest(1, 2), "frsqest", {"rt": 1, "ra": 2}),
                (fi(1, 2, 3), "fi", {"rt": 1, "ra": 2, "rb": 3})):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, ops)
        for word in (rr(0x1BA, 1, 2, 0), rr(0x3D5, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_estimate_bound_and_edges(self):
        reg = [[0] * 4 for _ in range(16)]
        # 1, 2, 3, -4: exact and rounded reciprocals.
        reg[2] = [bits(1.0), bits(2.0), bits(3.0), bits(-4.0)]
        # Zero, negative zero, denormal, huge: documented edges.
        reg[3] = [0, 0x80000000, 0x00000001, bits(1e38)]
        # Negative input to frsqest: sign bit zero, absolute.
        reg[4] = [bits(-9.0), bits(0.25), bits(123.456),
                  0x7F800000]  # exponent 255 sfp magnitude 2**128
        words = [frest(5, 2), frest(6, 3), frsqest(7, 4),
                 frest(2, 2),  # aliased target/source
                 bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), bits(1.0))
        self.assertEqual(int(got["r5_1"], 16), bits(0.5))
        self.assertEqual(int(got["r5_3"], 16), bits(-0.25))
        self.assertEqual(int(got["r6_0"], 16), 0x7FFFFFFF)
        self.assertEqual(int(got["r6_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r6_2"], 16), 0x7FFFFFFF)
        self.assertEqual(int(got["r6_3"], 16), 0)  # flushed
        self.assertEqual(int(got["r7_0"], 16) & 0x3FF, 0)
        self.assertLessEqual(
            abs(sfp_value(int(got["r7_0"], 16)) - 1.0 / 3.0)
            / (1.0 / 3.0), 2.0 ** -14)
        self.assertEqual(int(got["r7_1"], 16), bits(2.0))
        # Bound against the true values, estimate read as float.
        for lane, x in enumerate((1.0, 2.0, 3.0, -4.0)):
            est = sfp_value(int(got[f"r5_{lane}"], 16)) \
                if lane < 3 else None
            if est is not None:
                self.assertLessEqual(
                    abs(est - 1.0 / x) / abs(1.0 / x), 2.0 ** -14)

    def test_interpolate_sequence_and_manual_step(self):
        reg = [[0] * 4 for _ in range(16)]
        values = [3.0, 7.0, 0.1, 12345.678]
        reg[2] = [bits(v) for v in values]
        reg[3] = [bits(-v) for v in values]
        # Manual base/step word: sign 0, exponent 127, base
        # fraction 0, step fraction all ones; ra low bits vary.
        reg[4] = [0x3F8003FF] * 4
        reg[5] = [0, 0x00040000, 0x0007FFFF, 0xFFFF0000]
        words = [
            frest(6, 2), fi(7, 2, 6),        # reciprocal of reg2
            frsqest(8, 3), fi(9, 2, 8),      # rsqrt of abs(reg3)
            fi(10, 5, 4),                    # manual step
            fi(6, 2, 6),                     # aliased rb
            fi(2, 2, 6),                     # aliased ra
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        for lane, x in enumerate(values):
            recip = unpack(int(got[f"r7_{lane}"], 16))
            self.assertLessEqual(
                abs(recip - 1.0 / x) / (1.0 / x), 2.0 ** -14)
            rsqrt = unpack(int(got[f"r9_{lane}"], 16))
            self.assertLessEqual(
                abs(rsqrt - 1.0 / math.sqrt(x))
                / (1.0 / math.sqrt(x)), 2.0 ** -14)
        # Y = 0 gives the base itself; Y near 1 subtracts
        # almost the whole step (1023/8192 of the exponent).
        self.assertEqual(int(got["r10_0"], 16), bits(1.0))
        self.assertAlmostEqual(
            unpack(int(got["r10_2"], 16)),
            1.0 - (1023 / 8192) * (0x7FFFF / 2 ** 19), places=7)


if __name__ == "__main__":
    unittest.main()
