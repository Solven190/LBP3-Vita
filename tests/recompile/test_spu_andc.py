"""Synthetic SPU complement-logic tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
andc is ra & ~rb, orc is ra | ~rb, and eqv is ra ^ ~rb (bitwise
equivalence), per word slot; nand and nor already exist. Encodings
and semantics are from the public SPU ISA specification. No game
data.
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


def andc(rt, ra, rb):
    return rr(0x2C1, rt, ra, rb)


def orc(rt, ra, rb):
    return rr(0x2C9, rt, ra, rb)


def eqv(rt, ra, rb):
    return rr(0x249, rt, ra, rb)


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
        if m in ("andc", "orc", "eqv"):
            a, b = reg[o["ra"]], reg[o["rb"]]
            if m == "andc":
                out = [x & ~y & MASK for x, y in zip(a, b)]
            elif m == "orc":
                out = [(x | ~y) & MASK for x, y in zip(a, b)]
            else:
                out = [(x ^ ~y) & MASK for x, y in zip(a, b)]
            reg[o["rt"]] = out
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        pc = nxt
    return reg, pc


class SpuAndcTests(unittest.TestCase):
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
        for word, mnemonic in ((andc(1, 2, 3), "andc"),
                               (orc(1, 2, 3), "orc"),
                               (eqv(1, 2, 3), "eqv")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
        # Neighbours stay unknown, named by address and word:
        # orx and the double-precision compare beside fcgt.
        for word in (rr(0x1F0, 1, 2, 0), rr(0x2C3, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xFFFFFFFF, 0, 0xAAAAAAAA, 0x80000000]
        reg[2] = [0xFFFFFFFF, 0xFFFFFFFF, 0x55555555, 0x7FFFFFFF]
        reg[3] = [0x12345678, 0xDEADBEEF, 0x0F0F0F0F, 0xF0F0F0F0]
        words = [
            andc(4, 1, 2),   # all-ones masked out, zero stays zero
            orc(5, 1, 2),    # complement fills where rb is zero
            eqv(6, 1, 2),    # equal bits give ones
            andc(7, 3, 3),   # x & ~x is zero
            orc(8, 3, 3),    # x | ~x is all ones
            eqv(9, 3, 3),    # x ^ ~x is all ones
            eqv(10, 3, 1),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 0)
        self.assertEqual(int(got["r4_2"], 16), 0xAAAAAAAA)
        self.assertEqual(int(got["r5_1"], 16), 0)
        self.assertEqual(int(got["r5_2"], 16), 0xAAAAAAAA)
        self.assertEqual(int(got["r6_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r6_1"], 16), 0)
        self.assertEqual(int(got["r7_1"], 16), 0)
        self.assertEqual(int(got["r8_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r9_1"], 16), 0xFFFFFFFF)

    def test_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xFF00FF00, 0x0F0F0F0F, 0xAAAAAAAA, 0x12345678]
        reg[2] = [0x0FF00FF0, 0x33333333, 0x55555555, 0x87654321]
        words = [
            andc(1, 1, 2),   # target is ra
            orc(2, 1, 2),    # target is rb, reads updated r1
            eqv(1, 1, 1),    # target is both sources
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r1_0"], 16), 0xFFFFFFFF)


if __name__ == "__main__":
    unittest.main()
