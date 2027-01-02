"""Synthetic PPU multiply/divide and sign-extension tests.

Generated C++ is compiled with -Werror and compared against values
computed independently here. Division by zero and the signed
overflow case are architecturally undefined; the model traps by
name and writes nothing instead of guessing a result. No game data.
"""
import unittest

from test_ppu import BASE, BLR, run_generated, x
from ppu_decode import UnknownInstruction, decode
from ppu_lift import lift_block

MASK = (1 << 64) - 1
INT_MIN = 0x80000000
INT_MAX = 0x7FFFFFFF


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def ext(xo, rs, ra, rc=0):
    # extsb/extsh/extsw/cntlzw name the source RS and destination RA.
    return x(xo, rs, ra, 0, rc=rc)


class PpuMulTests(unittest.TestCase):
    def run_words(self, words, gpr):
        return run_generated(words, gpr, bytes(64))

    def test_decode_fields_and_unmodelled_forms(self):
        ins = decode(x(75, 5, 3, 4), BASE)
        self.assertEqual(ins.mnemonic, "mulhw")
        self.assertEqual(ins.ops, {"rt": 5, "ra": 3, "rb": 4})
        self.assertEqual(decode(x(11, 5, 3, 4, rc=1), BASE).mnemonic,
                         "mulhwu.")
        self.assertEqual(decode(x(491, 5, 3, 4), BASE).mnemonic, "divw")
        self.assertEqual(decode(x(459, 5, 3, 4), BASE).mnemonic, "divwu")
        # Source/destination fields are normalised: rt written, ra read.
        ins = decode(ext(954, 3, 5), BASE)
        self.assertEqual(ins.mnemonic, "extsb")
        self.assertEqual(ins.ops, {"rt": 5, "ra": 3})
        self.assertEqual(decode(ext(922, 3, 5, rc=1), BASE).mnemonic,
                         "extsh.")
        self.assertEqual(decode(ext(986, 3, 5), BASE).mnemonic, "extsw")
        self.assertEqual(decode(ext(26, 3, 5), BASE).mnemonic, "cntlzw")
        # Overflow-enable forms (OE bit adds 512 to xo), extsw record
        # form, a nonzero reserved field, stay unknown.
        for word in (x(75 + 512, 5, 3, 4), x(491 + 512, 5, 3, 4),
                     ext(986, 3, 5, rc=1), x(954, 3, 5, 1),
                     ext(59, 3, 5)):
            with self.subTest(word=hex(word)):
                with self.assertRaises(UnknownInstruction):
                    decode(word, BASE)

    def test_multiply_high_boundaries(self):
        cases = [
            # (mnemonic xo, a, b)
            (75, INT_MIN, 0xFFFFFFFF),   # product 2^31, high 0
            (75, INT_MAX, INT_MAX),      # high 0x3fffffff
            (75, 0xFFFF0000, 0x00010000),  # product -2^32, high -1
            (11, 0xFFFFFFFF, 0xFFFFFFFF),  # high 0xfffffffe, zero-extended
            (11, INT_MIN, 2),            # high 1
            (11, 0, 0xFFFFFFFF),         # high 0
        ]
        for xo, a, b in cases:
            with self.subTest(xo=xo, a=hex(a), b=hex(b)):
                gpr = [0] * 16
                gpr[3], gpr[4], gpr[5] = a, b, MASK
                got, tail = self.run_words([x(xo, 5, 3, 4), BLR], gpr)
                if xo == 75:
                    want = ((s32(a) * s32(b)) >> 32) & MASK
                else:
                    want = ((a * b) >> 32) & 0xFFFFFFFF
                self.assertEqual(int(got["gpr5"]), want)
                self.assertIn("trapped=0", tail)

    def test_divide_boundaries_and_record(self):
        cases = [
            (491, 0xFFFFFFF9, 2),        # -7 / 2 = -3, sign-extended
            (491, 7, 0xFFFFFFFE),        # 7 / -2 = -3
            (491, INT_MIN, 1),           # INT_MIN
            (491, INT_MAX, INT_MAX),     # 1
            (459, 0xFFFFFFFF, 2),        # 0x7fffffff
            (459, 0xFFFFFFFF, 0xFFFFFFFF),  # 1
            (459, 5, 7),                 # 0
        ]
        for xo, a, b in cases:
            with self.subTest(xo=xo, a=hex(a), b=hex(b)):
                gpr = [0] * 16
                gpr[3], gpr[4], gpr[5] = a, b, MASK
                got, tail = self.run_words([x(xo, 5, 3, 4), BLR], gpr)
                if xo == 491:
                    want = int(s32(a) / s32(b)) & MASK
                else:
                    want = a // b
                self.assertEqual(int(got["gpr5"]), want)
                self.assertIn("trapped=0", tail)
        # Record form: CR0 from the signed result.
        gpr = [0] * 16
        gpr[3], gpr[4] = 0xFFFFFFF9, 2
        got, _ = self.run_words([x(491, 5, 3, 4, rc=1), BLR], gpr)
        self.assertEqual(int(got["cr0"]), -1)

    def test_undefined_division_traps_by_name_and_writes_nothing(self):
        for xo, a, b, reason in (
                (491, 7, 0, "divw_undefined"),
                (491, INT_MIN, 0xFFFFFFFF, "divw_undefined"),
                (459, 7, 0, "divwu_undefined")):
            with self.subTest(xo=xo, a=hex(a), b=hex(b)):
                words = [x(xo, 5, 3, 4), x(266, 6, 3, 4), BLR]
                source = lift_block(words, BASE, "lifted")
                self.assertIn(f'trap_named', source)
                self.assertIn(reason, source)
                gpr = [0] * 16
                gpr[3], gpr[4], gpr[5], gpr[6] = a, b, 0x1234, 0x5678
                got, tail = self.run_words(words, gpr)
                self.assertIn("trapped=1", tail)
                self.assertEqual(int(got["gpr5"]), 0x1234)
                self.assertEqual(int(got["gpr6"]), 0x5678)

    def test_sign_extend_and_count_leading_zeros(self):
        gpr = [0] * 16
        gpr[3] = 0xDEADBEEF00000080
        gpr[4] = 0x0000000080008001
        words = [
            ext(954, 3, 5),    # extsb 0x80 -> -128
            ext(922, 4, 6),    # extsh 0x8001 -> -32767
            ext(986, 4, 7),    # extsw 0x80008001 sign-extended
            ext(954, 4, 8),    # extsb 0x01 -> 1
            ext(26, 3, 9),     # cntlzw of low word 0x80 -> 24
            ext(26, 4, 10),    # cntlzw of 0x80008001 -> 0
            BLR,
        ]
        got, tail = self.run_words(words, gpr)
        self.assertIn("trapped=0", tail)
        self.assertEqual(int(got["gpr5"]), (-128) & MASK)
        self.assertEqual(int(got["gpr6"]), (-32767) & MASK)
        self.assertEqual(int(got["gpr7"]), s32(0x80008001) & MASK)
        self.assertEqual(int(got["gpr8"]), 1)
        self.assertEqual(int(got["gpr9"]), 24)
        self.assertEqual(int(got["gpr10"]), 0)
        # Zero input counts all 32; record form sets CR0 equal for a
        # zero extension result.
        gpr = [0] * 16
        got, _ = self.run_words(
            [ext(26, 3, 5), ext(954, 3, 6, rc=1), BLR], gpr)
        self.assertEqual(int(got["gpr5"]), 32)
        self.assertEqual(int(got["gpr6"]), 0)
        self.assertEqual(int(got["cr0"]), 0)

    def test_64bit_multiply_divide_family(self):
        for xo, name in ((9, "mulhdu"), (73, "mulhd"),
                         (233, "mulld"), (457, "divdu"),
                         (489, "divd")):
            self.assertEqual(decode(x(xo, 5, 3, 4), BASE).mnemonic,
                             name)
            with self.assertRaises(UnknownInstruction):
                decode(x(xo + 512, 5, 3, 4), BASE)  # OE form
        gpr = [0] * 16
        gpr[3] = (-3) & MASK
        gpr[4] = 7
        words = [x(233, 5, 3, 4),    # mulld -21
                 x(73, 6, 3, 4),     # mulhd high of -21 = -1
                 x(9, 7, 3, 4),      # mulhdu high of (2^64-3)*7
                 x(489, 8, 3, 4),    # divd -3/7 = 0
                 x(457, 9, 4, 3),    # divdu 7 / (2^64-3) = 0
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertIn("trapped=0", tail)
        self.assertEqual(int(got["gpr5"]), (-21) & MASK)
        self.assertEqual(int(got["gpr6"]), MASK)
        self.assertEqual(int(got["gpr7"]),
                         (((1 << 64) - 3) * 7) >> 64)
        self.assertEqual(int(got["gpr8"]), 0)
        # Division by zero and INT64_MIN / -1 trap by name.
        for words in ([x(489, 5, 3, 0), BLR],
                      [x(457, 5, 3, 0), BLR]):
            got, tail = self.run_words(words, gpr)
            self.assertIn("trapped=1", tail)
        gpr[3] = 1 << 63
        gpr[4] = MASK
        got, tail = self.run_words([x(489, 5, 3, 4), BLR], gpr)
        self.assertIn("trapped=1", tail)


if __name__ == "__main__":
    unittest.main()
