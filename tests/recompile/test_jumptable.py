"""Synthetic jump-table discovery tests.

The documented pattern is a bounds check, a constant table base, a
scaled index, a table load and an indirect branch through CTR.
Generated C++ is compiled with -Werror and compared against the
reference interpreter in test_dispatch. No game data.
"""
import unittest

from test_dispatch import (BASE, BLR, NOP, b_insn, bc, d, mflr, mtctr,
                           bcctr, mtlr, reference, run_generated, x)
from ppu_functions import DiscoveryError, discover_functions


def cmpli(ra, imm):
    # cmpli bf=0, l=0, ra, imm
    return (10 << 26) | (ra << 16) | (imm & 0xFFFF)


# Layout (index: instruction):
#  0 mflr r6            11 case0: r3 = 10
#  1 r3 = index         12 b done
#  2 cmpli r3, 2        13 case1: r3 = 20
#  3 bgt default        14 b done
#  4 r4 = BASE >> 16    15 case2: r3 = 30
#  5 r4 += 80 (table)   16 b done
#  6 r5 = r3 * 4        17 default: r3 = 99
#  7 r7 = r4 + r5       18 done: mtlr r6
#  8 r8 = lwzx 0(r7)    19 blr
#  9 mtctr r8           20..22 table: case0, case1, case2
# 10 bctr
CASES = (BASE + 44, BASE + 52, BASE + 60)
DEFAULT = BASE + 68
TABLE = BASE + 80


def switch_words(index):
    return [
        mflr(6),
        d(14, 3, 0, index),
        cmpli(3, 2),
        bc(12, 1, 56),             # bgt default
        d(15, 4, 0, BASE >> 16),
        d(14, 4, 4, 80),
        d(7, 5, 3, 4),             # mulli r5, r3, 4
        x(266, 7, 4, 5),           # add r7, r4, r5
        x(23, 8, 0, 7),            # lwzx r8, 0, r7
        mtctr(8),
        bcctr(),
        d(14, 3, 0, 10),
        b_insn(24),                # b done
        d(14, 3, 0, 20),
        b_insn(16),
        d(14, 3, 0, 30),
        b_insn(8),
        d(14, 3, 0, 99),           # default
        mtlr(6),                   # done
        BLR,
        *CASES,
    ]


class JumpTableTests(unittest.TestCase):
    def compare(self, words):
        want_gpr, want_pc, want_lr, want_ctr = reference(
            words, BASE, memory_image=True)
        got, tail = run_generated(words, BASE, memory_image=True)
        for i in range(8):
            self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i], f"gpr{i}")
        self.assertIn(f"pc={want_pc} lr={want_lr} ctr={want_ctr} "
                      "trapped=0", tail)
        return got

    def test_table_targets_discovered_with_evidence(self):
        program = discover_functions(switch_words(0), BASE, [BASE])
        self.assertEqual(len(program.functions), 1)
        func = program.functions[0]
        self.assertEqual(len(func.jump_tables), 1)
        table = func.jump_tables[0]
        self.assertEqual(table.site, BASE + 8)
        self.assertEqual(table.table, TABLE)
        self.assertEqual(table.count, 3)
        self.assertEqual(table.targets, CASES)
        self.assertEqual(table.default, DEFAULT)
        for case in CASES:
            self.assertIn(case, func.labels)
            self.assertIn(case, program.chunks)
        self.assertIn(DEFAULT, program.chunks)

    def test_each_case_and_out_of_bounds_index(self):
        for index, want in ((0, 10), (1, 20), (2, 30), (3, 99),
                            (99, 99)):
            with self.subTest(index=index):
                got = self.compare(switch_words(index))
                self.assertEqual(int(got["gpr3"]), want)

    def test_out_of_range_and_misaligned_entries_are_named(self):
        words = switch_words(0)
        words[21] = BASE + 0x1000
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions(words, BASE, [BASE])
        self.assertIn("jump table", str(ctx.exception))
        self.assertIn(f"0x{BASE + 0x1000:08x}", str(ctx.exception))

        words = switch_words(0)
        words[20] = BASE + 46
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions(words, BASE, [BASE])
        self.assertIn("jump table", str(ctx.exception))
        self.assertIn("not 4-aligned", str(ctx.exception))

    def test_table_outside_image_is_named(self):
        words = switch_words(0)
        words[5] = d(14, 4, 4, 0x1000)   # table base past the image
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions(words, BASE, [BASE])
        self.assertIn("jump table", str(ctx.exception))
        self.assertIn("outside the image", str(ctx.exception))

    def test_incomplete_pattern_is_not_guessed(self):
        # No bounds check: the rest of the shape alone proves nothing,
        # so no table is recorded and the case address traps by name.
        words = switch_words(1)
        words[2] = NOP
        words[3] = NOP
        program = discover_functions(words, BASE, [BASE])
        self.assertEqual(program.functions[0].jump_tables, ())
        for case in CASES:
            self.assertNotIn(case, program.chunks)
        _, tail = run_generated(words, BASE, memory_image=True)
        self.assertIn("trapped=1", tail)
        self.assertIn(f"trap_address={CASES[1]}", tail)
        self.assertIn("trap_reason=unknown_pc", tail)


if __name__ == "__main__":
    unittest.main()
