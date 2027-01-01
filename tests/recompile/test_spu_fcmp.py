"""Synthetic SPU float compare and convert tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent reference below on boundary values.
fceq/fcgt compare each float lane, fcmeq/fcmgt compare magnitudes,
all-ones or zero per lane; two zeros compare equal and never
greater, whatever their signs. csflt/cuflt convert signed/unsigned
integers to float divided by 2**scale; cflts/cfltu multiply by
2**scale and convert with saturation to the signed/unsigned range.
The scale is an I8 field: 155 - I8 for csflt/cuflt, 173 - I8 for
cflts/cfltu, valid 0..127; outside that the documented result is
undefined, so the lift traps by name and writes nothing.
Encodings and semantics are from the public SPU ISA specification
(v1.2, Floating Compare Equal/Magnitude Equal/Greater Than/
Magnitude Greater Than, Convert Signed/Unsigned Integer to
Floating, Convert Floating to Signed/Unsigned Integer).

Documented divergence, consistent with fa/fs/fm: SPU single
precision is not IEEE 754 (extended exponent range, saturation,
flush behaviour), so lifted arithmetic is host float and exact
Cell results are not claimed. NaN conversion results are not
documented in the sections above; the lift guards them to zero
rather than invoking host undefined behaviour, and that choice is
unproven. No game data.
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


def fceq(rt, ra, rb):
    return rr(0x3C2, rt, ra, rb)


def fcmeq(rt, ra, rb):
    return rr(0x3CA, rt, ra, rb)


def fcgt(rt, ra, rb):
    return rr(0x2C2, rt, ra, rb)


def fcmgt(rt, ra, rb):
    return rr(0x2CA, rt, ra, rb)


def convert(op10, rt, ra, scale):
    # 10-bit opcode, then the I8 scale field, then RA, RT. The
    # assembler scale is encoded as 155 - scale (integer to
    # float) or 173 - scale (float to integer).
    base = 155 if op10 in (0x1DA, 0x1DB) else 173
    return (op10 << 22) | (((base - scale) & 0xFF) << 14) \
        | (ra << 7) | rt


def csflt(rt, ra, scale):
    return convert(0x1DA, rt, ra, scale)


def cuflt(rt, ra, scale):
    return convert(0x1DB, rt, ra, scale)


def cflts(rt, ra, scale):
    return convert(0x1D8, rt, ra, scale)


def cfltu(rt, ra, scale):
    return convert(0x1D9, rt, ra, scale)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def lanes(values):
    return [bits(v) for v in values]


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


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
        out = []
        for lane in range(4):
            a_bits = reg[o["ra"]][lane]
            a = struct.unpack("<f", struct.pack("<I", a_bits))[0]
            if m in ("fceq", "fcmeq", "fcgt", "fcmgt"):
                b = struct.unpack(
                    "<f", struct.pack("<I", reg[o["rb"]][lane]))[0]
                if m in ("fcmeq", "fcmgt"):
                    a, b = abs(a), abs(b)
                true = a == b if m in ("fceq", "fcmeq") else a > b
                out.append(0xFFFFFFFF if true else 0)
            elif m == "csflt":
                signed = a_bits - (1 << 32) if a_bits >> 31 else a_bits
                out.append(bits(f32(math.ldexp(
                    float(signed), -o["imm"]))))
            elif m == "cuflt":
                out.append(bits(f32(math.ldexp(
                    float(a_bits), -o["imm"]))))
            elif m == "cflts":
                product = math.ldexp(a, o["imm"]) \
                    if math.isfinite(a) else a
                if math.isnan(product):
                    out.append(0)
                elif product > 2 ** 31 - 1:
                    out.append(0x7FFFFFFF)
                elif product < -(2 ** 31):
                    out.append(0x80000000)
                else:
                    out.append(int(product) & 0xFFFFFFFF)
            elif m == "cfltu":
                product = math.ldexp(a, o["imm"]) \
                    if math.isfinite(a) else a
                if math.isnan(product) or product < 0:
                    out.append(0)
                elif product > 2 ** 32 - 1:
                    out.append(0xFFFFFFFF)
                else:
                    out.append(int(product))
            else:
                raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuFloatCompareConvertTests(unittest.TestCase):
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
                (fceq(1, 2, 3), "fceq", {"rt": 1, "ra": 2, "rb": 3}),
                (fcmeq(1, 2, 3), "fcmeq", {"rt": 1, "ra": 2, "rb": 3}),
                (fcgt(1, 2, 3), "fcgt", {"rt": 1, "ra": 2, "rb": 3}),
                (fcmgt(1, 2, 3), "fcmgt", {"rt": 1, "ra": 2, "rb": 3}),
                (csflt(1, 2, 0), "csflt", {"rt": 1, "ra": 2, "imm": 0}),
                (cuflt(1, 2, 127), "cuflt",
                 {"rt": 1, "ra": 2, "imm": 127}),
                (cflts(1, 2, 31), "cflts", {"rt": 1, "ra": 2, "imm": 31}),
                (cfltu(1, 2, 32), "cfltu", {"rt": 1, "ra": 2, "imm": 32})):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, ops)
        # Neighbours stay unknown, named by address and word: the
        # double-precision compares beside the single ones and the
        # frds/fesd convert encodings.
        for word in (rr(0x3C3, 1, 2, 3), rr(0x2C3, 1, 2, 3),
                     rr(0x3CB, 1, 2, 3), rr(0x2CB, 1, 2, 3),
                     (0x1DC << 22) | (2 << 7) | 1,
                     (0x1DD << 22) | (2 << 7) | 1):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_compare_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Lane 0: -0 against +0, equal, never greater. Lane 1:
        # negative against positive, magnitude greater. Lane 2:
        # NaN against itself, false everywhere. Lane 3: equal
        # magnitudes, opposite signs.
        reg[2] = [0x80000000, bits(-3.5), 0x7FC00000, bits(-2.0)]
        reg[3] = [0, bits(2.0), 0x7FC00000, bits(2.0)]
        words = [fceq(5, 2, 3), fcmeq(6, 2, 3), fcgt(7, 2, 3),
                 fcmgt(8, 2, 3), fceq(2, 2, 3), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r7_0"], 16), 0)
        self.assertEqual(int(got["r8_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r5_2"], 16), 0)
        self.assertEqual(int(got["r6_3"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r5_3"], 16), 0)

    def test_convert_boundaries_and_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[2] = [0x80000000, 0x7FFFFFFF, 3, 0xFFFFFFFF]
        reg[3] = lanes([1.5, -1.5, 2147483648.0, -2147483904.0])
        reg[4] = lanes([-0.5, 4294967296.0, 0.25, math.nan])
        words = [
            csflt(5, 2, 0),     # -2^31, 2^31 rounded, 3, -1
            cuflt(6, 2, 1),     # halved unsigned values
            csflt(7, 2, 31),    # scaled to about -1..0
            cflts(8, 3, 0),     # truncates, saturates both ends
            cfltu(9, 4, 0),     # negative to zero, saturates, NaN
            cflts(10, 3, 1),    # doubled, still saturating
            cuflt(2, 2, 0),     # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), bits(-2147483648.0))
        self.assertEqual(int(got["r5_3"], 16), bits(-1.0))
        self.assertEqual(int(got["r8_0"], 16), 1)
        self.assertEqual(int(got["r8_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r8_2"], 16), 0x7FFFFFFF)
        self.assertEqual(int(got["r8_3"], 16), 0x80000000)
        self.assertEqual(int(got["r9_0"], 16), 0)
        self.assertEqual(int(got["r9_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r9_3"], 16), 0)

    def test_scale_out_of_range_traps_named(self):
        # Scale 128 and -1 are outside the documented 0..127; the
        # lift traps by name and writes nothing.
        for word in (csflt(5, 2, 128), cflts(5, 2, -1)):
            reg = [[0] * 4 for _ in range(16)]
            reg[2] = lanes([1.0, 2.0, 3.0, 4.0])
            reg[5] = [0x11111111] * 4
            words = [word, bi(0)]
            reg[0] = [BASE + 4 * len(words), 0, 0, 0]
            got, out = run_generated(words, reg, bytes(64))
            self.assertIn("trapped=1", out)
            self.assertEqual(int(got["r5_0"], 16), 0x11111111)


if __name__ == "__main__":
    unittest.main()
