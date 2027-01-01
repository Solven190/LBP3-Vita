"""Synthetic SPU halfword logic and shift tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
andhi/xorhi sign-extend the 10-bit immediate to 16 bits and apply
it to each halfword. Halfword shifts take an independent count
per halfword: shlh/shlhi use the low five count bits and a count
of 16 or more gives zero, roth/rothi rotate by the low four
bits, and rotmah/rotmahi shift arithmetically right by the
two's complement of the low five count bits, 16 or more giving
the sign fill. Encodings and semantics are from the public SPU
instruction formats. No game data.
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


def ri7(op, rt, ra, imm):
    return (op << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def andhi(rt, ra, imm):
    return ri10(0x15, rt, ra, imm)


def xorhi(rt, ra, imm):
    return ri10(0x45, rt, ra, imm)


def roth(rt, ra, rb):
    return rr(0x05C, rt, ra, rb)


def rotmah(rt, ra, rb):
    return rr(0x05E, rt, ra, rb)


def shlh(rt, ra, rb):
    return rr(0x05F, rt, ra, rb)


def rothi(rt, ra, imm):
    return ri7(0x07C, rt, ra, imm)


def rotmahi(rt, ra, imm):
    return ri7(0x07E, rt, ra, imm)


def shlhi(rt, ra, imm):
    return ri7(0x07F, rt, ra, imm)


def halves(word):
    return (word >> 16) & 0xFFFF, word & 0xFFFF


def join(hi, lo):
    return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)


def s16(x):
    return x - 0x10000 if x & 0x8000 else x


def half_op(m, value, count):
    if m in ("shlh", "shlhi"):
        n = count & 31
        return 0 if n >= 16 else (value << n) & 0xFFFF
    if m in ("roth", "rothi"):
        n = count & 15
        return ((value << n) | (value >> (16 - n))) & 0xFFFF \
            if n else value
    # rotmah / rotmahi
    n = (-count) & 31
    if n >= 16:
        return 0xFFFF if value & 0x8000 else 0
    return (s16(value) >> n) & 0xFFFF


def reference(words, reg_bits):
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        imm = o.get("imm", 0)
        if m in ("andhi", "xorhi"):
            half = imm & 0xFFFF
            rep = (half << 16) | half
            oper = (lambda x: x & rep) if m == "andhi" \
                else (lambda x: x ^ rep)
            out = [oper(x) & MASK for x in reg[o["ra"]]]
        elif m in ("shlh", "roth", "rotmah"):
            out = []
            for a, b in zip(reg[o["ra"]], reg[o["rb"]]):
                a_hi, a_lo = halves(a)
                b_hi, b_lo = halves(b)
                out.append(join(half_op(m, a_hi, b_hi),
                                half_op(m, a_lo, b_lo)))
        elif m in ("shlhi", "rothi", "rotmahi"):
            out = []
            for a in reg[o["ra"]]:
                a_hi, a_lo = halves(a)
                out.append(join(half_op(m, a_hi, imm),
                                half_op(m, a_lo, imm)))
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc += 4
    return reg, pc


class SpuHlogicTests(unittest.TestCase):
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
            (andhi(1, 2, -1), "andhi"), (xorhi(1, 2, 511), "xorhi"),
            (roth(1, 2, 3), "roth"), (rotmah(1, 2, 3), "rotmah"),
            (shlh(1, 2, 3), "shlh"), (rothi(1, 2, -1), "rothi"),
            (rotmahi(1, 2, -16), "rotmahi"),
            (shlhi(1, 2, 31), "shlhi"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(andhi(1, 2, -512), BASE).ops["imm"],
                         -512)
        self.assertEqual(decode(rotmahi(1, 2, -16), BASE).ops["imm"],
                         -16)
        # Neighbours stay unknown: the would-be byte add
        # (no such instruction) and an unused RR encoding.
        for word in (rr(0x0D0, 1, 2, 3), rr(0x2A4, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction):
                decode(word, BASE)

    def test_logic_boundaries(self):
        regs = [[0] * 4 for _ in range(16)]
        regs[2] = [0xFFFF0000, 0x80007FFF, 0x12345678, 0xAAAAAAAA]
        words = [
            andhi(3, 2, -1),      # identity
            andhi(4, 2, 0),       # zero
            andhi(5, 2, -512),    # 0xFE00 in each half
            xorhi(6, 2, 511),     # 0x01FF in each half
            xorhi(7, 2, -1),      # invert
            andhi(2, 2, 255),     # aliased target
            bi(0),
        ]
        regs[0] = [BASE + 4 * len(words)] + [0] * 3
        self.compare(words, regs)

    def test_shift_boundaries(self):
        regs = [[0] * 4 for _ in range(16)]
        regs[2] = [0x80017FFF, 0xFFFF0001, 0x40008000, 0x0001FFFE]
        # Independent counts per half: 0/1, 15/16, 31/32(as 0 in
        # low five bits of 32 -> count half 0x0020), negative
        # counts for rotmah via two's complement halves.
        regs[3] = [0x00000001, 0x000F0010, 0x001F0020, 0xFFF0FFF1]
        words = [
            shlh(4, 2, 3),
            roth(5, 2, 3),
            rotmah(6, 2, 3),
            shlhi(7, 2, 0),
            shlhi(8, 2, 15),
            shlhi(9, 2, 16),
            shlhi(10, 2, 31),
            rothi(11, 2, 1),
            rothi(12, 2, -1),
            rothi(13, 2, 16),
            rotmahi(14, 2, 0),
            rotmahi(15, 2, -1),
            rotmahi(4, 2, -15),
            rotmahi(5, 2, -16),
            rotmahi(6, 2, -31),
            shlh(2, 2, 3),        # aliased target
            bi(0),
        ]
        regs[0] = [BASE + 4 * len(words)] + [0] * 3
        self.compare(words, regs)


if __name__ == "__main__":
    unittest.main()
