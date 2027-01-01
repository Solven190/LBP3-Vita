"""Synthetic SPU double-precision compare and convert tests.

Generated C++ is compiled with -Werror and compared slot by slot
against the independent reference below on boundary values.
dfceq/dfcgt compare each doubleword slot, dfcmeq/dfcmgt compare
magnitudes, all-ones or zero per doubleword; two zeros compare
equal and never greater, whatever their signs, and a NaN compares
false against everything, itself included. frds rounds each
double to single in the left word slot and zeroes the right;
fesd extends the single in the left word slot to double and
ignores the right. Encodings and semantics are from the public
SPU ISA specification (v1.2, Double Floating Compare Equal /
Magnitude Equal / Greater Than / Magnitude Greater Than, Floating
Round Double to Single, Floating Extend Single to Double, and
section 9.2.1: both conversions comply with IEEE except that some
implementations may force denormal inputs to zero).

Lifted arithmetic is host double/float with round-to-nearest-even,
the FPSCR default; FPSCR rounding modes and exception flags are
not modelled, and denormal inputs are not forced to zero. No
game data.
"""
import math
import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, rr, run_generated  # noqa: E402


def dfceq(rt, ra, rb):
    return rr(0x3C3, rt, ra, rb)


def dfcmeq(rt, ra, rb):
    return rr(0x3CB, rt, ra, rb)


def dfcgt(rt, ra, rb):
    return rr(0x2C3, rt, ra, rb)


def dfcmgt(rt, ra, rb):
    return rr(0x2CB, rt, ra, rb)


def frds(rt, ra):
    return rr(0x3B9, rt, ra, 0)


def fesd(rt, ra):
    return rr(0x3B8, rt, ra, 0)


def dwords(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return [bits >> 32, bits & 0xFFFFFFFF]


def slots(pair):
    return dwords(pair[0]) + dwords(pair[1])


def f32bits(value):
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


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

        def double(reg_no, slot):
            bits = (reg[reg_no][2 * slot] << 32) \
                | reg[reg_no][2 * slot + 1]
            return struct.unpack("<d", struct.pack("<Q", bits))[0]

        out = []
        for slot in range(2):
            if m in ("dfceq", "dfcmeq", "dfcgt", "dfcmgt"):
                a, b = double(o["ra"], slot), double(o["rb"], slot)
                if m in ("dfcmeq", "dfcmgt"):
                    a, b = abs(a), abs(b)
                true = a == b if m in ("dfceq", "dfcmeq") else a > b
                out += [0xFFFFFFFF, 0xFFFFFFFF] if true else [0, 0]
            elif m == "frds":
                out += [f32bits(double(o["ra"], slot)), 0]
            elif m == "fesd":
                single = struct.unpack(
                    "<f", struct.pack("<I", reg[o["ra"]][2 * slot]))[0]
                out += dwords(single)
            else:
                raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuDfCompareConvertTests(unittest.TestCase):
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
        for word, mnemonic, ops in (
                (dfceq(1, 2, 3), "dfceq", {"rt": 1, "ra": 2, "rb": 3}),
                (dfcmeq(1, 2, 3), "dfcmeq",
                 {"rt": 1, "ra": 2, "rb": 3}),
                (dfcgt(1, 2, 3), "dfcgt", {"rt": 1, "ra": 2, "rb": 3}),
                (dfcmgt(1, 2, 3), "dfcmgt",
                 {"rt": 1, "ra": 2, "rb": 3}),
                (frds(1, 2), "frds", {"rt": 1, "ra": 2}),
                (fesd(1, 2), "fesd", {"rt": 1, "ra": 2})):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, ops)
        # Neighbours stay unknown, named by address and word:
        # dftsv and fscrwr beside the converts.
        for word in (rr(0x3BF, 1, 2, 0), rr(0x3BA, 1, 2, 0)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_compare_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Slot 0: -0 against +0, equal, never greater. Slot 1:
        # negative against positive, magnitude greater.
        reg[2] = slots([-0.0, -3.5])
        reg[3] = slots([0.0, 2.0])
        # Slot 0: NaN against itself, false everywhere. Slot 1:
        # equal magnitudes, opposite signs; infinity greater.
        reg[4] = slots([math.nan, -2.0])
        reg[5] = slots([math.nan, 2.0])
        reg[6] = slots([math.inf, 1e308])
        words = [dfceq(7, 2, 3), dfcmeq(8, 2, 3), dfcgt(9, 2, 3),
                 dfcmgt(10, 2, 3), dfceq(11, 4, 5), dfcgt(12, 4, 5),
                 dfcmeq(13, 4, 5), dfcmgt(14, 4, 5),
                 dfcgt(15, 6, 3), dfceq(2, 2, 3), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r7_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r9_0"], 16), 0)
        self.assertEqual(int(got["r10_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r11_0"], 16), 0)
        self.assertEqual(int(got["r13_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r11_2"], 16), 0)
        self.assertEqual(int(got["r15_0"], 16), 0xFFFFFFFF)

    def test_convert_boundaries_and_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        # frds ties to even both ways; overflow to infinity;
        # denormal single result; signed zero.
        reg[2] = slots([1 + 2 ** -24, 1 + 3 * 2 ** -24])
        reg[3] = slots([3.5e38, 2.0 ** -140])
        reg[4] = slots([-0.0, -1.5])
        # fesd reads only the left word of each slot; the right
        # words are garbage that must be ignored. Denormal single
        # extends exactly; max single and infinity extend.
        reg[5] = [0x80000000, 0xDEADBEEF, 0x00000001, 0x12345678]
        reg[6] = [0x7F7FFFFF, 0xFFFFFFFF, 0x7F800000, 0xAAAAAAAA]
        words = [
            frds(7, 2),    # 1.0 (tie even down), 1 + 2^-22
            frds(8, 3),    # +inf, denormal 0x200
            frds(9, 4),    # -0, -1.5; right words zero
            fesd(10, 5),   # -0.0, 2^-149
            fesd(11, 6),   # max single as double, +inf
            frds(2, 2),    # aliased target/source
            fesd(5, 5),    # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r7_0"], 16), 0x3F800000)
        self.assertEqual(int(got["r7_2"], 16), 0x3F800002)
        self.assertEqual(int(got["r7_1"], 16), 0)
        self.assertEqual(int(got["r8_0"], 16), 0x7F800000)
        self.assertEqual(int(got["r8_2"], 16), 0x00000200)
        self.assertEqual(int(got["r9_0"], 16), 0x80000000)
        self.assertEqual([int(got["r10_2"], 16),
                          int(got["r10_3"], 16)],
                         dwords(2.0 ** -149))


if __name__ == "__main__":
    unittest.main()
