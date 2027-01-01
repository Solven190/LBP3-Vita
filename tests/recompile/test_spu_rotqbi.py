"""Synthetic SPU quadword rotate-by-bits tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Encodings and semantics are from the public SPU instruction
formats and assembly specification: the whole 128-bit quadword
moves by bits, word element 0 the most significant word.
rotqbi/rotqbii rotate left and shlqbi/shlqbii shift left by the
low three count bits; rotqmbi/rotqmbii shift right by the two's
complement of the low three count bits. Register counts come
from word element 0 only, so counts of 8, 127, 128 and negative
values are all masked to three bits. No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from test_spu import BASE, bi, run_generated  # noqa: E402

MASK128 = (1 << 128) - 1


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri7(op, rt, ra, imm):
    return (op << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def rotqbi(rt, ra, rb):
    return rr(0x1D8, rt, ra, rb)


def rotqmbi(rt, ra, rb):
    return rr(0x1D9, rt, ra, rb)


def shlqbi(rt, ra, rb):
    return rr(0x1DB, rt, ra, rb)


def rotqbii(rt, ra, imm):
    return ri7(0x1F8, rt, ra, imm)


def rotqmbii(rt, ra, imm):
    return ri7(0x1F9, rt, ra, imm)


def shlqbii(rt, ra, imm):
    return ri7(0x1FB, rt, ra, imm)


def quad_value(lanes):
    value = 0
    for lane in lanes:
        value = (value << 32) | lane
    return value


def lanes_of(value):
    return [(value >> shift) & 0xFFFFFFFF
            for shift in (96, 64, 32, 0)]


def quad(mnemonic, a, count):
    value = quad_value(a)
    if mnemonic in ("rotqbi", "rotqbii"):
        n = count & 7
        return lanes_of(((value << n) | (value >> (128 - n)))
                        & MASK128) if n else list(a)
    if mnemonic in ("rotqmbi", "rotqmbii"):
        return lanes_of(value >> ((-count) & 7))
    return lanes_of((value << (count & 7)) & MASK128)


def reference(words, reg_bits):
    reg = [list(lanes) for lanes in reg_bits]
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
        count = reg[o["rb"]][0] if "rb" in o else o["imm"]
        reg[o["rt"]] = quad(m, reg[o["ra"]], count)
        pc += 4
    return reg, pc


class SpuRotqbiTests(unittest.TestCase):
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
            (rotqbi(1, 2, 3), "rotqbi"), (rotqmbi(1, 2, 3), "rotqmbi"),
            (shlqbi(1, 2, 3), "shlqbi"),
            (rotqbii(1, 2, 7), "rotqbii"),
            (rotqmbii(1, 2, -1), "rotqmbii"),
            (shlqbii(1, 2, 7), "shlqbii"),
        ]
        for word, mnemonic in cases:
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops["rt"], 1)
            self.assertEqual(ins.ops["ra"], 2)
        self.assertEqual(decode(rotqbi(1, 2, 3), BASE).ops["rb"], 3)
        # Immediates are the documented u3/s3 values.
        self.assertEqual(decode(rotqbii(1, 2, 7), BASE).ops["imm"], 7)
        self.assertEqual(decode(rotqbii(1, 2, 0), BASE).ops["imm"], 0)
        self.assertEqual(decode(rotqmbii(1, 2, -1), BASE).ops["imm"], -1)
        self.assertEqual(decode(rotqmbii(1, 2, -4), BASE).ops["imm"], -4)
        self.assertEqual(decode(rotqmbii(1, 2, 3), BASE).ops["imm"], 3)
        self.assertEqual(decode(shlqbii(1, 2, 7), BASE).ops["imm"], 7)
        # Adjacent reserved slots stay unknown, named by address
        # and word.
        for word in (rr(0x1DA, 1, 2, 3), rr(0x1DE, 1, 2, 3),
                     ri7(0x1FA, 1, 2, 1), ri7(0x1FE, 1, 2, 1)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_register_count_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Distinct bytes with the top and bottom bits set, so a
        # rotate wrapping either end is visible.
        reg[1] = [0x80010203, 0x04050607, 0x08090A0B, 0x0C0D0E81]
        # Counts in word element 0; other lanes are garbage that
        # must be ignored. Only the low three bits count.
        reg[2] = [0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        reg[3] = [1, 9, 9, 9]
        reg[4] = [7, 9, 9, 9]
        reg[5] = [8, 9, 9, 9]            # masked to 0
        reg[6] = [127, 9, 9, 9]          # masked to 7
        reg[7] = [128, 9, 9, 9]          # masked to 0
        reg[8] = [0xFFFFFFFF, 9, 9, 9]   # -1: left 7, right 1
        reg[9] = [0xFFFFFFF8, 9, 9, 9]   # -8: masked to 0
        words = [
            rotqbi(10, 1, 2), rotqbi(11, 1, 3), rotqbi(12, 1, 4),
            rotqbi(13, 1, 5), rotqbi(14, 1, 6), rotqbi(15, 1, 7),
            shlqbi(10, 1, 3), shlqbi(11, 1, 4), shlqbi(12, 1, 8),
            rotqmbi(13, 1, 8),   # right 1
            rotqmbi(14, 1, 3),   # count 1: right 7
            rotqmbi(15, 1, 9),   # right 0
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r13_0"], 16), 0x40008101)
        self.assertEqual(int(got["r15_0"], 16), 0x80010203)
        # Rotate results alone for spot checks, since the shift
        # forms above overwrote r10..r15.
        words = [rotqbi(10, 1, 3), rotqbi(11, 1, 4),
                 rotqbi(12, 1, 5), shlqbi(13, 1, 3),
                 rotqmbi(14, 1, 8), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        # Left 1: top bit wraps to the bottom.
        self.assertEqual(int(got["r10_0"], 16), 0x00020406)
        self.assertEqual(int(got["r10_3"], 16), 0x181A1D03)
        # Left 7 and masked-to-0 identity.
        self.assertEqual(int(got["r11_3"], 16), 0x068740C0)
        self.assertEqual(int(got["r12_0"], 16), 0x80010203)
        self.assertEqual(int(got["r12_3"], 16), 0x0C0D0E81)
        # Shift left 1 loses the top bit, no wrap.
        self.assertEqual(int(got["r13_0"], 16), 0x00020406)
        self.assertEqual(int(got["r13_3"], 16), 0x181A1D02)
        # Shift right 1 zeroes the top bit.
        self.assertEqual(int(got["r14_0"], 16), 0x40008101)
        self.assertEqual(int(got["r14_3"], 16), 0x86068740)

    def test_immediate_and_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x80010203, 0x04050607, 0x08090A0B, 0x0C0D0E81]
        reg[2] = [0x10111213, 0x14151617, 0x18191A1B, 0x1C1D1E1F]
        words = [
            rotqbii(3, 1, 0),
            rotqbii(4, 1, 1),
            rotqbii(5, 1, 7),
            rotqmbii(6, 1, -1),   # right 1
            rotqmbii(7, 1, 1),    # right by (-1) & 7 = 7
            rotqmbii(8, 1, 0),    # right 0
            shlqbii(9, 1, 1),
            shlqbii(10, 1, 7),
            shlqbii(11, 1, 0),
            rotqbii(1, 1, 7),     # aliased source/target
            rotqmbi(2, 2, 2),     # aliased source/count/target:
            # count is word 0 low bits 3, right by 5.
            shlqbi(1, 1, 1),      # count read before the write:
            # word 0 after the rotate, low bits masked.
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x80010203)
        self.assertEqual(int(got["r4_3"], 16), 0x181A1D03)
        self.assertEqual(int(got["r6_0"], 16), 0x40008101)
        self.assertEqual(int(got["r8_0"], 16), 0x80010203)
        self.assertEqual(int(got["r9_3"], 16), 0x181A1D02)
        self.assertEqual(int(got["r11_3"], 16), 0x0C0D0E81)


if __name__ == "__main__":
    unittest.main()
