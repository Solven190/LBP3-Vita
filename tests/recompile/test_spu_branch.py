"""Synthetic SPU conditional branch tests.

brz/brnz test word element 0 (the preferred slot) of the named
register; brhz/brhnz test halfword element 1, the low half of
that word. The target is relative to the branch address.
Generated C++ is compiled with -Werror and compared against the
independent expectations below, taken and not taken. Discovery
treats a conditional target as a label chunk, never a seed, and
both paths stay reachable. Encodings and semantics are from the
public SPU ISA specification. No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))
sys.path.insert(0, os.path.dirname(__file__))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from spu_dispatch import DiscoveryError, discover_spu  # noqa: E402
from test_spu import BASE, ai, bi, il, ri16, rr, run_generated  # noqa: E402


def cond(op, rt, target_index, index):
    return ri16(op, rt, target_index - index)


def brz(rt, t, i):
    return cond(0x040, rt, t, i)


def brnz(rt, t, i):
    return cond(0x042, rt, t, i)


def brhz(rt, t, i):
    return cond(0x044, rt, t, i)


def brhnz(rt, t, i):
    return cond(0x046, rt, t, i)


def br(t, i):
    return ri16(0x064, 0, t - i)


# Each conditional branch selects a marker: taken writes the
# second value, fallthrough the first. r1 holds the condition;
# the fallthrough path overwrites r1 (aliasing) and must not
# change the decision already made.
WORDS = [
    brz(1, 3, 0),        # 0
    il(2, 111),          # 1 fallthrough marker
    br(4, 2),            # 2
    il(2, 222),          # 3 taken marker
    brnz(1, 7, 4),       # 4
    il(3, 33),           # 5
    br(8, 6),            # 6
    il(3, 44),           # 7
    brhz(1, 11, 8),      # 8
    il(4, 55),           # 9
    br(12, 10),          # 10
    il(4, 66),           # 11
    brhnz(1, 15, 12),    # 12
    il(5, 77),           # 13
    br(16, 14),          # 14
    il(5, 88),           # 15
    bi(0),               # 16 return via r0 preset below
]


def expected(word0):
    low_half_zero = (word0 & 0xFFFF) == 0
    return {
        2: 222 if word0 == 0 else 111,
        3: 44 if word0 != 0 else 33,
        4: 66 if low_half_zero else 55,
        5: 88 if not low_half_zero else 77,
    }


class SpuBranchTests(unittest.TestCase):
    def test_decode_forms_and_neighbours(self):
        for word, name in ((brz(9, 5, 2), "brz"),
                           (brnz(9, 5, 2), "brnz"),
                           (brhz(9, 5, 2), "brhz"),
                           (brhnz(9, 1, 2), "brhnz")):
            ins = decode(word, BASE + 8)
            self.assertEqual(ins.mnemonic, name)
            self.assertEqual(ins.ops["rt"], 9)
        self.assertEqual(decode(brz(9, 5, 2), BASE + 8).ops["target"],
                         BASE + 20)
        self.assertEqual(decode(brhnz(9, 1, 2), BASE + 8).ops["target"],
                         BASE + 4)
        # Indirect conditional branches and iret stay unknown.
        for word in (rr(0x128, 1, 2, 0), rr(0x129, 1, 2, 0),
                     rr(0x12A, 1, 2, 0), rr(0x12B, 1, 2, 0),
                     rr(0x1AA, 0, 0, 0)):
            with self.assertRaises(UnknownInstruction):
                decode(word, BASE)

    def test_taken_and_not_taken(self):
        # word0 values crossing the halfword boundary: a nonzero
        # high half with zero low half must take brhz, not brz.
        for word0 in (0, 1, 0x00010000, 0xFFFF0000, 0x0000FFFF,
                      0xFFFFFFFF, 0x80000000):
            regs = [[0] * 4 for _ in range(6)]
            regs[0] = [BASE + 4 * len(WORDS), 0, 0, 0]
            regs[1] = [word0, 0xDEADBEEF, 0, 0]
            result, _ = run_generated(WORDS, regs, [0] * 16)
            self.assertEqual(result["trapped"], "0", hex(word0))
            for reg, value in expected(word0).items():
                self.assertEqual(int(result[f"r{reg}_0"], 16), value,
                                 (hex(word0), reg))

    def test_backward_loop_and_discovery(self):
        # r1 counts down from 3; brnz loops until zero.
        words = [ai(1, 1, -1), brnz(1, 0, 1), il(2, 7), bi(0)]
        regs = [[0] * 4 for _ in range(3)]
        regs[0] = [BASE + 16, 0, 0, 0]
        regs[1] = [3, 3, 3, 3]
        result, _ = run_generated(words, regs, [0] * 16)
        self.assertEqual(result["trapped"], "0")
        self.assertEqual(int(result["r1_0"], 16), 0)
        self.assertEqual(int(result["r2_0"], 16), 7)

        program = discover_spu([(BASE, WORDS)], BASE)
        # Conditional targets are chunks, never seeds; both the
        # target and the fallthrough stay reachable.
        self.assertEqual(program.seeds, (BASE,))
        for index in (1, 3, 5, 7, 9, 11, 13, 15):
            self.assertIn(BASE + 4 * index, program.chunks)
            self.assertIn(BASE + 4 * index, program.reachable)
        # A conditional target outside the image is named.
        bad = [brz(1, 9, 0), bi(0)]
        with self.assertRaises(DiscoveryError) as caught:
            discover_spu([(BASE, bad)], BASE)
        self.assertIn("outside the image", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
