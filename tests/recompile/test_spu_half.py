"""Synthetic SPU halfword add/subtract/compare tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Each 32-bit lane holds two independent 16-bit halfwords; results
wrap modulo 2^16 and never carry between halves. Encodings and
semantics are from the public SPU instruction formats and
assembly specification. No game data.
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
HMASK = 0xFFFF


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def ah(rt, ra, rb):
    return rr(0x0C8, rt, ra, rb)


def sfh(rt, ra, rb):
    return rr(0x048, rt, ra, rb)


def ceqh(rt, ra, rb):
    return rr(0x3C8, rt, ra, rb)


def cgth(rt, ra, rb):
    return rr(0x248, rt, ra, rb)


def ahi(rt, ra, imm):
    return ri10(0x1D, rt, ra, imm)


def sfhi(rt, ra, imm):
    return ri10(0x0D, rt, ra, imm)


def ceqhi(rt, ra, imm):
    return ri10(0x7D, rt, ra, imm)


def cgthi(rt, ra, imm):
    return ri10(0x4D, rt, ra, imm)


def halves(lane):
    return (lane >> 16) & HMASK, lane & HMASK


def join(hi, lo):
    return ((hi & HMASK) << 16) | (lo & HMASK)


def signed16(value):
    return value - (1 << 16) if value >> 15 else value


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
        b = reg[o["rb"]] if "rb" in o else None
        imm = o.get("imm", 0)
        if m == "ah":
            out = [join(halves(x)[0] + halves(y)[0],
                        halves(x)[1] + halves(y)[1])
                   for x, y in zip(a, b)]
        elif m == "sfh":
            out = [join(halves(y)[0] - halves(x)[0],
                        halves(y)[1] - halves(x)[1])
                   for x, y in zip(a, b)]
        elif m == "ahi":
            out = [join(halves(x)[0] + imm, halves(x)[1] + imm)
                   for x in a]
        elif m == "sfhi":
            out = [join(imm - halves(x)[0], imm - halves(x)[1])
                   for x in a]
        elif m == "ceqh":
            out = [join(HMASK if halves(x)[0] == halves(y)[0] else 0,
                        HMASK if halves(x)[1] == halves(y)[1] else 0)
                   for x, y in zip(a, b)]
        elif m == "cgth":
            out = [join(
                HMASK if signed16(halves(x)[0]) >
                signed16(halves(y)[0]) else 0,
                HMASK if signed16(halves(x)[1]) >
                signed16(halves(y)[1]) else 0)
                for x, y in zip(a, b)]
        elif m == "ceqhi":
            out = [join(HMASK if halves(x)[0] == (imm & HMASK) else 0,
                        HMASK if halves(x)[1] == (imm & HMASK) else 0)
                   for x in a]
        elif m == "cgthi":
            out = [join(
                HMASK if signed16(halves(x)[0]) > imm else 0,
                HMASK if signed16(halves(x)[1]) > imm else 0)
                for x in a]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuHalfTests(unittest.TestCase):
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
            (ah(1, 2, 3), "ah"), (sfh(1, 2, 3), "sfh"),
            (ceqh(1, 2, 3), "ceqh"), (cgth(1, 2, 3), "cgth"),
            (ahi(1, 2, -1), "ahi"), (sfhi(1, 2, 5), "sfhi"),
            (ceqhi(1, 2, -512), "ceqhi"),
            (cgthi(1, 2, 511), "cgthi"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(ahi(1, 2, -512), BASE).ops["imm"],
                         -512)
        # Adjacent forms stay unknown, named by address and word:
        # the would-be byte add (no such instruction) and
        # an unused RR encoding below clz.
        for word in (rr(0x0D0, 1, 2, 3), rr(0x2A4, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_add_subtract_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Halves: 0x7FFF/0xFFFF, 0x8000/0x0001, 0/0x8000,
        # 0x1234/0xFFFE.
        reg[1] = [0x7FFFFFFF, 0x80000001, 0x00008000, 0x1234FFFE]
        reg[2] = [0x00010001, 0xFFFF8000, 0x8000FFFF, 0xEDCB0002]
        words = [
            ah(3, 1, 2),       # wraps per half, no cross carry
            sfh(4, 1, 2),
            ahi(5, 1, 511),
            ahi(6, 1, -512),
            sfhi(7, 1, 1),
            sfhi(8, 1, -1),
            ah(1, 1, 2),       # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x80000000)
        self.assertEqual(int(got["r3_2"], 16), 0x80007FFF)
        self.assertEqual(int(got["r4_0"], 16), 0x80020002)
        self.assertEqual(int(got["r6_1"], 16), 0x7E00FE01)

    def test_compare_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Signed halves: 32767/-1, -32768/0, 5/5, -512/511.
        reg[1] = [0x7FFFFFFF, 0x80000000, 0x00050005, 0xFE0001FF]
        reg[2] = [0x80000000, 0x7FFFFFFF, 0x00050006, 0xFE000200]
        words = [
            ceqh(3, 1, 2),
            cgth(4, 1, 2),     # signed per half
            ceqhi(5, 1, -1),
            ceqhi(6, 1, 5),
            cgthi(7, 1, -1),
            cgthi(8, 1, 511),
            cgthi(9, 1, -512),
            cgth(1, 1, 2),     # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_2"], 16), 0xFFFF0000)
        self.assertEqual(int(got["r4_0"], 16), 0xFFFF0000)
        self.assertEqual(int(got["r4_1"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r5_0"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r7_3"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r9_3"], 16), 0x0000FFFF)


if __name__ == "__main__":
    unittest.main()
