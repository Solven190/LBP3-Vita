"""Synthetic SPU masked logical halfword rotate and ilh tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
rotmh/rotmhi shift each halfword logically right by the two's
complement of the low five count bits, 16 or more giving zero
(the logical twin of rotmah/rotmahi, which sign-fill). ilh loads
the unsigned 16-bit immediate into every halfword. Encodings and
semantics are from the public SPU instruction formats. No game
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


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri7(op, rt, ra, imm):
    return (op << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def rotmh(rt, ra, rb):
    return rr(0x05D, rt, ra, rb)


def rotmhi(rt, ra, imm):
    return ri7(0x07D, rt, ra, imm)


def ilh(rt, imm):
    return ri16(0x083, rt, imm)


def halves(word):
    return (word >> 16) & 0xFFFF, word & 0xFFFF


def join(hi, lo):
    return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)


def half_op(value, count):
    n = (-count) & 31
    return 0 if n >= 16 else value >> n


def reference(words, reg_bits):
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        if m == "ilh":
            half = o["imm"] & 0xFFFF
            out = [join(half, half)] * 4
        elif m == "rotmh":
            out = []
            for a, b in zip(reg[o["ra"]], reg[o["rb"]]):
                a_hi, a_lo = halves(a)
                b_hi, b_lo = halves(b)
                out.append(join(half_op(a_hi, b_hi),
                                half_op(a_lo, b_lo)))
        elif m == "rotmhi":
            out = []
            for a in reg[o["ra"]]:
                a_hi, a_lo = halves(a)
                out.append(join(half_op(a_hi, o["imm"]),
                                half_op(a_lo, o["imm"])))
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuRotmhTests(unittest.TestCase):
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
            (rotmh(1, 2, 3), "rotmh"),
            (rotmhi(1, 2, -1), "rotmhi"),
            (ilh(1, 0x8000), "ilh"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(rotmhi(1, 2, -16), BASE).ops["imm"],
                         -16)
        # ilh immediate is unsigned, like ilhu/iohl.
        self.assertEqual(decode(ilh(1, 0xFFFF), BASE).ops["imm"],
                         0xFFFF)
        # Neighbours stay unknown: fsmbi (RI16) and the would-be
        # byte add (no such instruction).
        for word in (ri16(0x065, 1, 0), rr(0x0D0, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction):
                decode(word, BASE)

    def test_rotmh_boundaries(self):
        regs = [[0] * 4 for _ in range(16)]
        regs[2] = [0x80017FFF, 0xFFFF0001, 0x40008000, 0x0001FFFE]
        # Independent counts per half: 0/-1 (shift 0/1), -15/-16
        # (shift 15/16 -> zero), -31/32 (shift 31 -> zero, low
        # five bits of 32 are 0), positive 1 (two's complement
        # 31 -> zero).
        regs[3] = [0x0000FFFF, 0xFFF1FFF0, 0xFFE10020, 0x00010001]
        words = [
            rotmh(4, 2, 3),
            rotmhi(5, 2, 0),
            rotmhi(6, 2, -1),
            rotmhi(7, 2, -15),
            rotmhi(8, 2, -16),
            rotmhi(9, 2, -31),
            rotmhi(10, 2, 1),
            rotmh(2, 2, 3),       # aliased target
            bi(0),
        ]
        regs[0] = [BASE + 4 * len(words)] + [0] * 3
        self.compare(words, regs)

    def test_ilh_boundaries(self):
        regs = [[0] * 4 for _ in range(16)]
        regs[2] = [0x12345678] * 4
        words = [
            ilh(3, 0),
            ilh(4, 1),
            ilh(5, 0x7FFF),
            ilh(6, 0x8000),
            ilh(7, 0xFFFF),
            ilh(2, 0xABCD),       # overwrites source register
            bi(0),
        ]
        regs[0] = [BASE + 4 * len(words)] + [0] * 3
        self.compare(words, regs)


if __name__ == "__main__":
    unittest.main()
