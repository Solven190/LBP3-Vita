"""Synthetic SPU select-mask generation tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary masks.
fsmbi expands each of its 16 immediate bits to a byte, fsmb the
rightmost 16 bits of the preferred slot, fsmh the rightmost 8
bits to halfwords, and fsm the rightmost 4 bits to words; bits
map left to right onto the result. Encodings and semantics are
from the public SPU ISA specification. No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, run_generated  # noqa: E402


def rr(op, rt, ra):
    # The rb field is unused (///) in these forms.
    return (op << 21) | (ra << 7) | rt


def fsm(rt, ra):
    return rr(0x1B4, rt, ra)


def fsmh(rt, ra):
    return rr(0x1B5, rt, ra)


def fsmb(rt, ra):
    return rr(0x1B6, rt, ra)


def fsmbi(rt, imm):
    return (0x065 << 23) | ((imm & 0xFFFF) << 7) | rt


def expand(mask, count, width):
    # Bit count-1-j fills element j, left to right.
    value = 0
    for j in range(count):
        if mask >> (count - 1 - j) & 1:
            value |= ((1 << width) - 1) << (128 - width * (j + 1))
    return [(value >> shift) & 0xFFFFFFFF
            for shift in (96, 64, 32, 0)]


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
        if m == "fsmbi":
            out = expand(o["imm"], 16, 8)
        elif m == "fsmb":
            out = expand(reg[o["ra"]][0] & 0xFFFF, 16, 8)
        elif m == "fsmh":
            out = expand(reg[o["ra"]][0] & 0xFF, 8, 16)
        elif m == "fsm":
            out = expand(reg[o["ra"]][0] & 0xF, 4, 32)
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuFsmTests(unittest.TestCase):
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
        for word, mnemonic in ((fsm(1, 2), "fsm"),
                               (fsmh(1, 2), "fsmh"),
                               (fsmb(1, 2), "fsmb")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2})
        ins = decode(fsmbi(1, 0x8001), BASE)
        self.assertEqual(ins.mnemonic, "fsmbi")
        self.assertEqual(ins.ops, {"rt": 1, "imm": 0x8001})
        # Adjacent gather forms stay unknown, named by address
        # and word: gb, gbh, gbb below fsm.
        for word in (rr(0x1B0, 1, 2), rr(0x1B1, 1, 2),
                     rr(0x1B2, 1, 2)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_immediate_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        words = [
            fsmbi(1, 0x0000),
            fsmbi(2, 0xFFFF),
            fsmbi(3, 0x8001),   # first and last byte only
            fsmbi(4, 0x7310),   # documented example shape
            fsmbi(5, 0xAAAA),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r1_0"], 16), 0)
        self.assertEqual(int(got["r2_3"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r3_0"], 16), 0xFF000000)
        self.assertEqual(int(got["r3_3"], 16), 0x000000FF)
        self.assertEqual(int(got["r4_0"], 16), 0x00FFFFFF)
        self.assertEqual(int(got["r4_1"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r4_2"], 16), 0x000000FF)
        self.assertEqual(int(got["r4_3"], 16), 0)
        self.assertEqual(int(got["r5_0"], 16), 0xFF00FF00)

    def test_register_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Junk above the used bits and in other lanes must not
        # leak into the mask; only the preferred slot counts.
        reg[1] = [0xDEAD8001, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        reg[2] = [0x123456A5, 0, 0, 0]
        reg[3] = [0xFFFFFFF9, 0, 0, 0]
        reg[4] = [0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        words = [
            fsmb(5, 1),
            fsmh(6, 2),     # low byte 0xA5
            fsm(7, 3),      # low nibble 0x9
            fsmb(8, 4),     # zero mask
            fsm(3, 3),      # aliased target/source
            fsmbi(1, 0x0F0F),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), 0xFF000000)
        self.assertEqual(int(got["r5_3"], 16), 0x000000FF)
        self.assertEqual(int(got["r6_0"], 16), 0xFFFF0000)
        self.assertEqual(int(got["r6_1"], 16), 0xFFFF0000)
        self.assertEqual(int(got["r6_2"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r6_3"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r7_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r7_1"], 16), 0)
        self.assertEqual(int(got["r7_2"], 16), 0)
        self.assertEqual(int(got["r7_3"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r8_0"], 16), 0)


if __name__ == "__main__":
    unittest.main()
