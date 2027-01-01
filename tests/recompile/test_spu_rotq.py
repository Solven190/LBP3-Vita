"""Synthetic SPU quadword rotate-by-bytes tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Encodings and semantics are from the public SPU instruction
formats and assembly specification: the quadword is sixteen
bytes, byte 0 the most significant byte of word element 0.
rotqby/rotqbyi rotate left by the low four count bits;
rotqmby/rotqmbyi shift right by the two's complement of the low
five count bits, sixteen or more giving zero; shlqby/shlqbyi
shift left by the low five count bits, sixteen or more giving
zero. Register counts come from word element 0 only. No game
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


def rotqby(rt, ra, rb):
    return rr(0x1DC, rt, ra, rb)


def rotqmby(rt, ra, rb):
    return rr(0x1DD, rt, ra, rb)


def shlqby(rt, ra, rb):
    return rr(0x1DF, rt, ra, rb)


def rotqbyi(rt, ra, imm):
    return ri7(0x1FC, rt, ra, imm)


def rotqmbyi(rt, ra, imm):
    return ri7(0x1FD, rt, ra, imm)


def shlqbyi(rt, ra, imm):
    return ri7(0x1FF, rt, ra, imm)


def reg_bytes(lanes):
    out = []
    for lane in lanes:
        out += [(lane >> shift) & 0xFF for shift in (24, 16, 8, 0)]
    return out


def lanes_of(byte_list):
    return [int.from_bytes(bytes(byte_list[i:i + 4]), "big")
            for i in range(0, 16, 4)]


def quad(mnemonic, a, count):
    data = reg_bytes(a)
    if mnemonic in ("rotqby", "rotqbyi"):
        n = count & 0xF
        return lanes_of(data[n:] + data[:n])
    if mnemonic in ("rotqmby", "rotqmbyi"):
        n = (-count) & 0x1F
        if n >= 16:
            return [0] * 4
        return lanes_of([0] * n + data[:16 - n])
    n = count & 0x1F
    if n >= 16:
        return [0] * 4
    return lanes_of(data[n:] + [0] * n)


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


class SpuRotqTests(unittest.TestCase):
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
            (rotqby(1, 2, 3), "rotqby"), (rotqmby(1, 2, 3), "rotqmby"),
            (shlqby(1, 2, 3), "shlqby"),
            (rotqbyi(1, 2, -4), "rotqbyi"),
            (rotqmbyi(1, 2, -4), "rotqmbyi"),
            (shlqbyi(1, 2, 4), "shlqbyi"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(rotqbyi(1, 2, -4), BASE).ops["imm"], -4)
        self.assertEqual(decode(rotqmbyi(1, 2, -16), BASE).ops["imm"], -16)
        self.assertEqual(decode(shlqbyi(1, 2, 31), BASE).ops["imm"], 31)
        # Adjacent forms stay unknown, named by address and word:
        # the by-bits quadword forms and the reserved slot
        # between rotqmby and shlqby.
        for word in (rr(0x1D8, 1, 2, 3), rr(0x1D9, 1, 2, 3),
                     rr(0x1DB, 1, 2, 3), rr(0x1DE, 1, 2, 3),
                     ri7(0x1F8, 1, 2, 1), ri7(0x1FE, 1, 2, 1)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_register_count_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Bytes 0x00..0x0F, so every result byte names its origin.
        reg[1] = [0x00010203, 0x04050607, 0x08090A0B, 0x0C0D0E0F]
        # Counts in word element 0; other lanes are garbage that
        # must be ignored.
        reg[2] = [0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        reg[3] = [1, 9, 9, 9]
        reg[4] = [15, 9, 9, 9]
        reg[5] = [16, 9, 9, 9]           # rotate 0, shifts away
        reg[6] = [31, 9, 9, 9]           # rotate 15, shifts away
        reg[7] = [0xFFFFFFFF, 9, 9, 9]   # -1: rotate 15, right 1
        reg[8] = [0xFFFFFFF0, 9, 9, 9]   # -16: right 16, all away
        reg[9] = [0xFFFFFFE1, 9, 9, 9]   # -31: right 31, all away
        words = [
            rotqby(10, 1, 2), rotqby(11, 1, 3), rotqby(12, 1, 4),
            rotqby(13, 1, 5), rotqby(14, 1, 6), rotqby(15, 1, 7),
            shlqby(10, 1, 3),
            rotqmby(11, 1, 7),   # right 1
            rotqmby(12, 1, 8),   # right 16: zero
            rotqmby(13, 1, 9),   # right 31: zero
            rotqmby(14, 1, 3),   # count 1: right 31, zero
            shlqby(15, 1, 5),    # left 16: zero
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r15_0"], 16), 0)
        # Re-run the rotate results alone for spot checks, since
        # the shift forms above overwrote r10..r15.
        words = [rotqby(10, 1, 3), rotqby(11, 1, 4),
                 rotqby(12, 1, 7), shlqby(13, 1, 4),
                 rotqmby(14, 1, 7), bi(0)]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r10_0"], 16), 0x01020304)
        self.assertEqual(int(got["r10_3"], 16), 0x0D0E0F00)
        self.assertEqual(int(got["r11_0"], 16), 0x0F000102)
        self.assertEqual(int(got["r12_0"], 16), 0x0F000102)
        self.assertEqual(int(got["r13_0"], 16), 0x0F000000)
        self.assertEqual(int(got["r13_1"], 16), 0)
        self.assertEqual(int(got["r14_0"], 16), 0x00000102)
        self.assertEqual(int(got["r14_3"], 16), 0x0B0C0D0E)

    def test_immediate_and_aliasing(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0x00010203, 0x04050607, 0x08090A0B, 0x0C0D0E0F]
        reg[2] = [0x10111213, 0x14151617, 0x18191A1B, 0x1C1D1E1F]
        words = [
            rotqbyi(3, 1, 0),
            rotqbyi(4, 1, 1),
            rotqbyi(5, 1, 15),
            rotqbyi(6, 1, -1),     # left 15
            rotqbyi(7, 1, -16),    # left 0
            rotqmbyi(8, 1, -1),    # right 1
            rotqmbyi(9, 1, -15),   # right 15
            rotqmbyi(10, 1, -16),  # right 16: zero
            rotqmbyi(11, 1, 1),    # right 31: zero
            shlqbyi(12, 1, 1),
            shlqbyi(13, 1, 15),
            shlqbyi(14, 1, 16),    # zero
            shlqbyi(15, 1, 31),    # zero
            rotqbyi(1, 1, 4),      # aliased source/target
            rotqmby(2, 2, 2),      # aliased source/count/target
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x00010203)
        self.assertEqual(int(got["r5_0"], 16), 0x0F000102)
        self.assertEqual(int(got["r6_0"], 16), 0x0F000102)
        self.assertEqual(int(got["r7_0"], 16), 0x00010203)
        self.assertEqual(int(got["r9_3"], 16), 0x00000000)
        self.assertEqual(int(got["r10_0"], 16), 0)
        self.assertEqual(int(got["r13_0"], 16), 0x0F000000)
        self.assertEqual(int(got["r1_0"], 16), 0x04050607)
        self.assertEqual(int(got["r1_3"], 16), 0x00010203)


if __name__ == "__main__":
    unittest.main()
