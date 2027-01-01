"""Synthetic SPU carry/borrow extended tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Per word slot, with t the least-significant bit of the rt input
(the remaining rt input bits are reserved and ignored):
addx is ra + rb + t, cg is the carry-out of ra + rb, cgx the
carry-out of ra + rb + t, sfx is rb - ra - 1 + t, bg is 1 when
rb >= ra unsigned, and bgx is 1 when rb - ra - 1 + t does not
borrow. Encodings and semantics are from the public SPU ISA
specification. No game data.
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


def addx(rt, ra, rb):
    return rr(0x340, rt, ra, rb)


def cg(rt, ra, rb):
    return rr(0x0C2, rt, ra, rb)


def cgx(rt, ra, rb):
    return rr(0x342, rt, ra, rb)


def sfx(rt, ra, rb):
    return rr(0x341, rt, ra, rb)


def bg(rt, ra, rb):
    return rr(0x042, rt, ra, rb)


def bgx(rt, ra, rb):
    return rr(0x343, rt, ra, rb)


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
        if m in ("addx", "cg", "cgx", "sfx", "bg", "bgx"):
            a, b, t = reg[o["ra"]], reg[o["rb"]], reg[o["rt"]]
            out = []
            for x, y, z in zip(a, b, t):
                bit = z & 1
                if m == "addx":
                    out.append((x + y + bit) & MASK)
                elif m == "cg":
                    out.append(1 if x + y > MASK else 0)
                elif m == "cgx":
                    out.append(1 if x + y + bit > MASK else 0)
                elif m == "sfx":
                    out.append((y - x - 1 + bit) & MASK)
                elif m == "bg":
                    out.append(1 if y >= x else 0)
                else:
                    out.append(1 if y - x - 1 + bit >= 0 else 0)
            reg[o["rt"]] = out
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        pc = nxt
    return reg, pc


class SpuCarryTests(unittest.TestCase):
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
        for word, mnemonic in ((addx(1, 2, 3), "addx"),
                               (cg(1, 2, 3), "cg"),
                               (cgx(1, 2, 3), "cgx"),
                               (sfx(1, 2, 3), "sfx"),
                               (bg(1, 2, 3), "bg"),
                               (bgx(1, 2, 3), "bgx")):
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
        # Neighbours stay unknown, named by address and word:
        # orx and the unused encoding beside bgx.
        for word in (rr(0x1F0, 1, 2, 0), rr(0x344, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Lane pairs cross the carry and borrow edges both ways.
        reg[1] = [0xFFFFFFFF, 0xFFFFFFFF, 0, 0x80000000]
        reg[2] = [1, 0, 0, 0x80000000]
        # rt inputs: carry-in 1, 0, garbage above a 1, garbage
        # above a 0; only the least-significant bit may count.
        reg[4] = [1, 0, 0xFFFFFFFD, 0xFFFFFFFE]
        reg[5] = [1, 0, 0xFFFFFFFD, 0xFFFFFFFE]
        reg[6] = [1, 0, 0xFFFFFFFD, 0xFFFFFFFE]
        reg[7] = [1, 0, 0xFFFFFFFD, 0xFFFFFFFE]
        words = [
            addx(4, 1, 2),  # wraps, holds, carry-in alone, sums
            cg(8, 1, 2),    # carry, none, none, carry
            cgx(5, 1, 2),   # carry-in decides lanes 1 and 2
            sfx(6, 1, 2),   # borrow-in decides lanes 2 and 3
            bg(9, 1, 2),    # rb below, below, equal, equal
            bgx(7, 1, 2),   # equal lanes split on the borrow-in
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 1)
        self.assertEqual(int(got["r4_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r4_2"], 16), 1)
        self.assertEqual(int(got["r8_0"], 16), 1)
        self.assertEqual(int(got["r8_1"], 16), 0)
        self.assertEqual(int(got["r5_1"], 16), 0)
        self.assertEqual(int(got["r5_2"], 16), 0)
        self.assertEqual(int(got["r6_2"], 16), 0)
        self.assertEqual(int(got["r6_3"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r9_2"], 16), 1)
        self.assertEqual(int(got["r7_2"], 16), 1)
        self.assertEqual(int(got["r7_3"], 16), 0)

    def test_aliasing_and_chain(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xFFFFFFFF, 0xFFFFFFFE, 5, 0]
        reg[2] = [2, 2, 5, 0]
        reg[3] = [1, 0, 1, 0]
        words = [
            cg(3, 1, 2),    # carry into the rt addx then reads
            addx(4, 1, 2),  # rt starts zero: no carry-in
            addx(3, 1, 2),  # target is the carry register itself
            sfx(1, 1, 2),   # target is ra
            bgx(2, 1, 2),   # target is rb, reads updated r1
            cgx(1, 1, 1),   # target is both sources and carry-in
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 1)
        self.assertEqual(int(got["r3_0"], 16), 2)
        self.assertEqual(int(got["r3_2"], 16), 10)


if __name__ == "__main__":
    unittest.main()
