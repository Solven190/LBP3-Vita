"""Synthetic SPU gather-bits tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary masks.
gb gathers the rightmost bit of each word, gbh of each halfword,
and gbb of each byte, element 0 becoming the most significant
gathered bit; the value lands in the rightmost bits of the
preferred slot and every other bit is zero. This is the inverse
of the fsm select-mask generation. Encodings and semantics are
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


def gb(rt, ra):
    return rr(0x1B0, rt, ra)


def gbh(rt, ra):
    return rr(0x1B1, rt, ra)


def gbb(rt, ra):
    return rr(0x1B2, rt, ra)


def fsmb(rt, ra):
    return rr(0x1B6, rt, ra)


def gather(lanes, width):
    # Rightmost bit of each element, element 0 most significant.
    value = 0
    for lane in lanes:
        value = (value << 32) | lane
    count = 128 // width
    out = 0
    for j in range(count):
        element = value >> (128 - width * (j + 1)) & (
            (1 << width) - 1)
        out = (out << 1) | (element & 1)
    return [out, 0, 0, 0]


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
        if m == "gb":
            out = gather(reg[o["ra"]], 32)
        elif m == "gbh":
            out = gather(reg[o["ra"]], 16)
        elif m == "gbb":
            out = gather(reg[o["ra"]], 8)
        elif m == "fsmb":
            mask = reg[o["ra"]][0] & 0xFFFF
            value = 0
            for j in range(16):
                if mask >> (15 - j) & 1:
                    value |= 0xFF << (120 - 8 * j)
            out = [(value >> shift) & 0xFFFFFFFF
                   for shift in (96, 64, 32, 0)]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuGatherTests(unittest.TestCase):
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
        for word, mnemonic in ((gb(1, 2), "gb"),
                               (gbh(1, 2), "gbh"),
                               (gbb(1, 2), "gbb")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2})
        # Neighbours stay unknown, named by address and word:
        # the unused encoding between gbb and fsm, and avgb.
        for word in (rr(0x1B3, 1, 2), rr(0x0D3, 1, 2)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_word_and_halfword_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Only rightmost bits count: junk above them, and
        # elements differing only above the low bit, must not
        # leak into the gathered value.
        reg[1] = [0xFFFFFFFE, 0x00000001, 0x80000000, 0x7FFFFFFF]
        reg[2] = [0x00010000, 0x00000001, 0xFFFF0000, 0x0000FFFF]
        reg[3] = [0xFFFFFFFF] * 4
        reg[4] = [0xFFFEFFFE] * 4
        words = [
            gb(5, 1),       # 0,1,0,1 -> 0x5
            gbh(6, 2),      # halfwords 1,0,0,1,1,0,0,1 -> 0x99
            gb(7, 3),       # all ones -> 0xF
            gbh(8, 4),      # low bits all zero -> 0
            gbh(2, 2),      # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), 0x5)
        self.assertEqual(int(got["r5_1"], 16), 0)
        self.assertEqual(int(got["r6_0"], 16), 0x99)
        self.assertEqual(int(got["r7_0"], 16), 0xF)
        self.assertEqual(int(got["r8_0"], 16), 0)
        self.assertEqual(int(got["r2_0"], 16), 0x99)
        self.assertEqual(int(got["r2_3"], 16), 0)

    def test_byte_boundaries_and_fsm_inverse(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x01000100, 0x00010001, 0x01010000, 0x00000101]
        reg[2] = [0x0000A5C3, 0, 0, 0]
        words = [
            gbb(3, 1),      # bytes above -> 0xA5C3
            fsmb(4, 2),     # expand mask 0xA5C3 to bytes
            gbb(5, 4),      # gather back: inverse of fsmb
            gbb(1, 1),      # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0xA5C3)
        self.assertEqual(int(got["r3_1"], 16), 0)
        self.assertEqual(int(got["r5_0"], 16), 0xA5C3)
        self.assertEqual(int(got["r1_0"], 16), 0xA5C3)
        self.assertEqual(int(got["r1_3"], 16), 0)


if __name__ == "__main__":
    unittest.main()
