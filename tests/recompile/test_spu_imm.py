"""Synthetic SPU byte-logic and extended-immediate tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Byte logic immediates (andbi/orbi/xorbi) use the low eight bits
of the signed 10-bit immediate in every byte; orhi sign-extends
the immediate to 16 bits and ORs it into each halfword; ilhu
loads an unsigned 16-bit immediate into the high half of each
word and iohl ORs an unsigned 16-bit immediate into the low
half of rt itself, so the pair forms a full 32-bit constant.
Encodings and semantics are from the public SPU instruction
formats and assembly specification. No game data.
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


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def andbi(rt, ra, imm):
    return ri10(0x16, rt, ra, imm)


def orbi(rt, ra, imm):
    return ri10(0x06, rt, ra, imm)


def xorbi(rt, ra, imm):
    return ri10(0x46, rt, ra, imm)


def orhi(rt, ra, imm):
    return ri10(0x05, rt, ra, imm)


def ilhu(rt, imm):
    return ri16(0x082, rt, imm)


def iohl(rt, imm):
    return ri16(0x0C1, rt, imm)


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
        imm = o.get("imm", 0)
        if m in ("andbi", "orbi", "xorbi"):
            byte = imm & 0xFF
            rep = byte * 0x01010101
            oper = {"andbi": lambda x: x & rep,
                    "orbi": lambda x: x | rep,
                    "xorbi": lambda x: x ^ rep}[m]
            out = [oper(x) & MASK for x in reg[o["ra"]]]
        elif m == "orhi":
            half = imm & 0xFFFF
            rep = (half << 16) | half
            out = [(x | rep) & MASK for x in reg[o["ra"]]]
        elif m == "ilhu":
            out = [((imm & 0xFFFF) << 16)] * 4
        elif m == "iohl":
            out = [(x | (imm & 0xFFFF)) & MASK
                   for x in reg[o["rt"]]]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuImmTests(unittest.TestCase):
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
        cases = [
            (andbi(1, 2, -1), "andbi"), (orbi(1, 2, 255), "orbi"),
            (xorbi(1, 2, -128), "xorbi"), (orhi(1, 2, -512), "orhi"),
            (ilhu(1, 0x8000), "ilhu"), (iohl(1, 0xFFFF), "iohl"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        # RI10 immediates stay signed 10-bit; RI16 constant
        # immediates are unsigned 16-bit.
        self.assertEqual(decode(andbi(1, 2, -512), BASE).ops["imm"],
                         -512)
        self.assertEqual(decode(ilhu(1, 0xFFFF), BASE).ops["imm"],
                         0xFFFF)
        self.assertEqual(decode(iohl(1, 0x8000), BASE).ops["imm"],
                         0x8000)
        # Adjacent forms stay unknown, named by address and word:
        # fsmbi (RI16) and the would-be byte add.
        for word in (ri16(0x065, 1, 0), rr(0x0D0, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_byte_logic_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x807FFF00, 0x01020304, 0xFE008001, 0xFFFFFFFF]
        words = [
            andbi(3, 1, 0x0F),
            andbi(4, 1, -1),     # low eight bits: 0xFF, identity
            andbi(5, 1, 256),    # low eight bits: 0x00
            orbi(6, 1, 0x80),
            orbi(7, 1, -512),    # low eight bits: 0x00
            xorbi(8, 1, -1),     # invert every byte
            xorbi(9, 1, 511),    # low eight bits: 0xFF
            xorbi(10, 1, 0),
            andbi(1, 1, 0x3C),   # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x000F0F00)
        self.assertEqual(int(got["r4_0"], 16), 0x807FFF00)
        self.assertEqual(int(got["r5_1"], 16), 0)
        self.assertEqual(int(got["r6_0"], 16), 0x80FFFF80)
        self.assertEqual(int(got["r8_0"], 16), 0x7F8000FF)
        self.assertEqual(int(got["r1_3"], 16), 0x3C3C3C3C)

    def test_orhi_and_constant_formation(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x00010002, 0x80007FFF, 0xFFFFFFFF, 0]
        words = [
            orhi(3, 1, 511),     # 0x01FF into each halfword
            orhi(4, 1, -512),    # sign-extended: 0xFE00 each half
            orhi(5, 1, -1),      # 0xFFFF each half: all ones
            orhi(6, 1, 0),
            ilhu(7, 0x1234),
            iohl(7, 0x5678),     # pair forms 0x12345678
            ilhu(8, 0xFFFF),
            iohl(8, 0x0001),     # 0xFFFF0001, unsigned immediate
            ilhu(9, 0),
            iohl(9, 0x8000),
            iohl(1, 0x00FF),     # OR into rt itself, high kept
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x01FF01FF)
        self.assertEqual(int(got["r4_3"], 16), 0xFE00FE00)
        self.assertEqual(int(got["r5_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r7_2"], 16), 0x12345678)
        self.assertEqual(int(got["r8_0"], 16), 0xFFFF0001)
        self.assertEqual(int(got["r9_1"], 16), 0x00008000)
        self.assertEqual(int(got["r1_0"], 16), 0x000100FF)


if __name__ == "__main__":
    unittest.main()
