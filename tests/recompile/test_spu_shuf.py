"""Synthetic SPU shuffle and masked-rotate tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Encodings and semantics are from the public SPU instruction
formats and assembly specification: shufb selects each result
byte from ra, rb, or the constants 0, 0x80, 0xFF by the control
byte in rc; rotm/rotma right-shift each word by the two's
complement of the low six bits of the count, logically or
algebraically. No game data.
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


def ri7(op, rt, ra, imm):
    return (op << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def rrr(op, rt, ra, rb, rc):
    return (op << 28) | (rc << 21) | (rb << 14) | (ra << 7) | rt


def shufb(rt, ra, rb, rc):
    return rrr(0x0B, rt, ra, rb, rc)


def rotm(rt, ra, rb):
    return rr(0x059, rt, ra, rb)


def rotma(rt, ra, rb):
    return rr(0x05A, rt, ra, rb)


def rotmi(rt, ra, imm):
    return ri7(0x079, rt, ra, imm)


def rotmai(rt, ra, imm):
    return ri7(0x07A, rt, ra, imm)


def signed(value):
    return value - (1 << 32) if value >> 31 else value


def reg_bytes(lanes):
    out = []
    for lane in lanes:
        out += [(lane >> shift) & 0xFF for shift in (24, 16, 8, 0)]
    return out


def lanes_of(byte_list):
    return [int.from_bytes(bytes(byte_list[i:i + 4]), "big")
            for i in range(0, 16, 4)]


def shuffle(a, b, c):
    both = reg_bytes(a) + reg_bytes(b)
    out = []
    for ctrl in reg_bytes(c):
        if ctrl & 0x80:
            # 10xxxxxx: 0x80, 110xxxxx: 0, 111xxxxx: 0xFF.
            if ctrl & 0x40 == 0:
                out.append(0x80)
            elif ctrl & 0x20:
                out.append(0xFF)
            else:
                out.append(0)
        else:
            out.append(both[ctrl & 0x1F])
    return lanes_of(out)


def shift_right(value, count, algebraic):
    # Count is the two's complement of the low six bits, so a
    # count of 32 or more shifts the whole word away.
    amount = (-count) & 63
    if algebraic:
        if amount >= 32:
            return MASK if value >> 31 else 0
        return (signed(value) >> amount) & MASK
    return value >> amount if amount < 32 else 0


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
        a = reg[o["ra"]] if "ra" in o else None
        if m == "shufb":
            out = shuffle(a, reg[o["rb"]], reg[o["rc"]])
        elif m in ("rotm", "rotma"):
            b = reg[o["rb"]]
            out = [shift_right(x, y, m == "rotma")
                   for x, y in zip(a, b)]
        elif m in ("rotmi", "rotmai"):
            out = [shift_right(x, o["imm"], m == "rotmai")
                   for x in a]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuShufTests(unittest.TestCase):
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
            (shufb(1, 2, 3, 4), "shufb"), (rotm(1, 2, 3), "rotm"),
            (rotma(1, 2, 3), "rotma"), (rotmi(1, 2, -4), "rotmi"),
            (rotmai(1, 2, -32), "rotmai"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(shufb(1, 2, 3, 4), BASE).ops["rc"], 4)
        self.assertEqual(decode(rotmi(1, 2, -4), BASE).ops["imm"], -4)
        self.assertEqual(decode(rotmai(1, 2, 63), BASE).ops["imm"], 63)
        # Adjacent forms stay unknown, named by address and word:
        # the would-be byte add (no such instruction),
        # unused RRR encodings.
        for word in (rr(0x0D0, 1, 2, 3),
                     rrr(0x09, 1, 2, 3, 4), 0x9FFFFFFF):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_shuffle_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Bytes 0x00..0x0F in ra, 0x10..0x1F in rb.
        reg[1] = [0x00010203, 0x04050607, 0x08090A0B, 0x0C0D0E0F]
        reg[2] = [0x10111213, 0x14151617, 0x18191A1B, 0x1C1D1E1F]
        # Reverse byte order, then every special pattern family
        # including payload bits below the pattern bits.
        reg[3] = [0x1F1E1D1C, 0x1B1A1918, 0x17161514, 0x13121110]
        reg[4] = [0x8000C0E0, 0x9FBFDF00, 0xFFBF801F, 0xC1E17F9F]
        reg[5] = [0x00010203, 0x10111213, 0x1F0F8000, 0xE0C0FF1F]
        words = [
            shufb(6, 1, 2, 3),    # full reverse across both regs
            shufb(7, 1, 2, 4),    # 0x80 / 0 / 0xFF patterns
            shufb(8, 1, 1, 5),    # same source twice
            shufb(3, 1, 2, 3),    # aliased control/target
            shufb(1, 1, 2, 5),    # aliased source/target
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r6_0"], 16), 0x1F1E1D1C)
        self.assertEqual(int(got["r6_3"], 16), 0x13121110)
        self.assertEqual(int(got["r7_0"], 16), 0x800000FF)
        self.assertEqual(int(got["r7_1"], 16), 0x80800000)
        self.assertEqual(int(got["r7_2"], 16), 0xFF80801F)
        self.assertEqual(int(got["r7_3"], 16), 0x00FF1F80)

    def test_masked_rotate_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x80000001, 0x7FFFFFFF, 0xFFFFFFFF, 0x12345678]
        # Counts: right 1, right 31, right 32 (all away), and a
        # positive low-six-bits value (right 63, also all away).
        reg[2] = [0xFFFFFFFF, 0xFFFFFFE1, 0xFFFFFFE0, 1]
        reg[3] = [0, 0xFFFFFFC0, 32, 63]  # right 0, 64, 32, 1
        words = [
            rotm(4, 1, 2),
            rotma(5, 1, 2),        # sign copies shifted in
            rotm(6, 1, 3),
            rotma(7, 1, 3),
            rotmi(8, 1, -4),
            rotmai(9, 1, -4),
            rotmi(10, 1, -32),     # whole word shifted away
            rotmai(11, 1, -32),    # sign fill only
            rotmi(12, 1, 0),
            rotmai(13, 1, 63),     # right 1 via two's complement
            rotm(2, 1, 2),         # aliased count/target
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 0x40000000)
        self.assertEqual(int(got["r4_1"], 16), 0x00000000)
        self.assertEqual(int(got["r4_2"], 16), 0)
        self.assertEqual(int(got["r5_0"], 16), 0xC0000000)
        self.assertEqual(int(got["r5_1"], 16), 0x00000000)
        self.assertEqual(int(got["r5_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r5_3"], 16), 0)
        self.assertEqual(int(got["r6_0"], 16), 0x80000001)
        self.assertEqual(int(got["r6_3"], 16), 0x091A2B3C)
        self.assertEqual(int(got["r10_3"], 16), 0)
        self.assertEqual(int(got["r11_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r11_1"], 16), 0)
        self.assertEqual(int(got["r13_3"], 16), 0x091A2B3C)


if __name__ == "__main__":
    unittest.main()
