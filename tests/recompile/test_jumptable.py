"""Synthetic jump-table discovery tests.

The documented patterns are a bounds check, a constant table base, a
scaled index, a table load and an indirect branch through CTR; and
the offset-table form: bounds check branching to a dispatch block
that loads the table base from the TOC, scales the index with
rldic, loads a signed offset, sign-extends and adds the base.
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


def cmpli_bf(bf, ra, imm):
    return (10 << 26) | (bf << 23) | (ra << 16) | (imm & 0xFFFF)


def rldic(rt, ra, sh, mb):
    return ((30 << 26) | (ra << 21) | (rt << 16) |
            ((sh & 31) << 11) | ((mb & 31) << 6) |
            ((mb >> 5) << 5) | (2 << 2) | ((sh >> 5) << 1))


# Offset-table layout (index: instruction), TOC slot at word 30
# holds TABLE; entries are signed offsets from TABLE:
#  0 mflr r6            13 case0: r3 = 10
#  1 r4 = index         14 b done
#  2 cmpli cr7, r4, 2   15 case1: r3 = 20
#  3 bc not-gt dispatch 16 b done
#  4 default: r3 = 99   17 case2: r3 = 30
#  5 b done             18 b done
#  6 dispatch: lwz r11, toc_slot(r2)
#  7 r9 = rldic r4, 2, 30   19 done: mtlr r6
#  8 r0 = lwzx r9, r11      20 blr
#  9 extsw r0, r0           21..23 table offsets
# 10 add r0, r0, r11
# 11 mtctr r0
# 12 bctr
OFFSET_CASES = (BASE + 52, BASE + 60, BASE + 68)
OFFSET_TABLE = BASE + 84
OFFSET_TOC = BASE + 120


def offset_switch_words(index):
    return [
        mflr(6),
        d(14, 4, 0, index),
        cmpli_bf(7, 4, 2),
        bc(4, 29, 12),             # bc not-gt -> dispatch (word 6)
        d(14, 3, 0, 99),           # default
        b_insn(56),                # b done (word 19)
        d(32, 11, 2, 0),          # lwz r11, 0(r2) TOC slot
        rldic(9, 4, 2, 30),
        x(23, 0, 9, 11),           # lwzx r0, r9, r11
        x(986, 0, 0, 0),           # extsw r0, r0
        x(266, 0, 0, 11),          # add r0, r0, r11
        mtctr(0),
        bcctr(),
        d(14, 3, 0, 10),           # case0
        b_insn(24),                # b done
        d(14, 3, 0, 20),           # case1
        b_insn(16),
        d(14, 3, 0, 30),           # case2
        b_insn(8),
        mtlr(6),                   # done
        BLR,
        *[(case - OFFSET_TABLE) & 0xFFFFFFFF
          for case in OFFSET_CASES],
        0, 0, 0, 0, 0, 0,
        OFFSET_TABLE,              # TOC slot (word 30)
    ]


def rldicr(rt, ra, sh, mb):
    return ((30 << 26) | (ra << 21) | (rt << 16) |
            ((sh & 31) << 11) | ((mb & 31) << 6) | ((mb >> 5) << 5) |
            (1 << 2) | ((sh >> 5) << 1))


def rldicl(rt, ra, sh, mb):
    return ((30 << 26) | (ra << 21) | (rt << 16) |
            ((sh & 31) << 11) | ((mb & 31) << 6) | ((mb >> 5) << 5) |
            ((sh >> 5) << 1))


# Offset-table variant seen in real code: bounds check branches
# greater-than to the default, fallthrough copies the index with
# rldicl, loads the table base from the TOC, scales with rldicr
# sh=2 mb=61, then lwzx/extsw/add/mtctr/bcctr as above.
RLDICR_CASES = (BASE + 48, BASE + 56, BASE + 64)
RLDICR_DEFAULT = BASE + 72
RLDICR_TABLE = BASE + 84


def rldicr_switch_words(index):
    return [
        mflr(6),
        d(14, 4, 0, index),
        cmpli_bf(7, 4, 2),
        bc(12, 29, 60),            # bc gt -> default (word 18)
        rldicl(31, 4, 0, 32),      # index copy, low word kept
        d(32, 11, 2, 0),           # lwz r11, 0(r2) TOC slot
        rldicr(9, 31, 2, 61),
        x(23, 0, 9, 11),           # lwzx r0, r9, r11
        x(986, 0, 0, 0),           # extsw r0, r0
        x(266, 0, 0, 11),          # add r0, r0, r11
        mtctr(0),
        bcctr(),
        d(14, 3, 0, 10),           # case0
        b_insn(24),                # b done
        d(14, 3, 0, 20),           # case1
        b_insn(16),
        d(14, 3, 0, 30),           # case2
        b_insn(8),
        d(14, 3, 0, 99),           # default
        mtlr(6),                   # done
        BLR,
        *[(case - RLDICR_TABLE) & 0xFFFFFFFF
          for case in RLDICR_CASES],
        0, 0, 0, 0, 0, 0,
        RLDICR_TABLE,              # TOC slot (word 30)
    ]


def rlwinm(rs, ra, sh, mb, me):
    return ((21 << 26) | (rs << 21) | (ra << 16) | (sh << 11) |
            (mb << 6) | (me << 1))


# Offset-table variant seen in real code: the index is the low
# byte of a source register (rlwinm mask copy before the bounds
# check), a prologue sits between cmpli and the greater-than
# branch to the default, and dispatch scales the source itself
# with rlwinm sh=2, me=29 (mb keeps only the index bits), then
# lwzx/extsw/add/mtctr/bcctr as above.
RLWINM_CASES = (BASE + 60, BASE + 68, BASE + 76)
RLWINM_DEFAULT = BASE + 84
RLWINM_TABLE = BASE + 96


def rlwinm_switch_words(index):
    return [
        mflr(6),
        d(14, 9, 0, index),
        rlwinm(9, 0, 0, 24, 31),   # r0 = r9 & 0xff
        cmpli_bf(7, 0, 2),
        NOP,                       # prologue
        NOP,
        bc(12, 29, 60),            # bc gt -> default (word 21)
        d(32, 11, 2, 0),           # lwz r11, 0(r2) TOC slot
        rlwinm(9, 9, 2, 22, 29),   # r9 = (r9 & 0xff) * 4
        x(23, 0, 9, 11),           # lwzx r0, r9, r11
        x(986, 0, 0, 0),           # extsw r0, r0
        x(266, 0, 0, 11),          # add r0, r0, r11
        mtctr(0),
        bcctr(),
        NOP,
        d(14, 3, 0, 10),           # case0 (word 15)
        b_insn(24),                # b done
        d(14, 3, 0, 20),           # case1
        b_insn(16),
        d(14, 3, 0, 30),           # case2
        b_insn(8),
        d(14, 3, 0, 99),           # default (word 21)
        mtlr(6),                   # done
        BLR,
        *[(case - RLWINM_TABLE) & 0xFFFFFFFF
          for case in RLWINM_CASES],
        0, 0, 0,
        RLWINM_TABLE,              # TOC slot (word 30)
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

    def test_offset_table_targets_discovered_with_toc(self):
        program = discover_functions(
            offset_switch_words(0), BASE, [BASE], toc=OFFSET_TOC)
        func = program.functions[0]
        self.assertEqual(len(func.jump_tables), 1)
        table = func.jump_tables[0]
        self.assertEqual(table.table, OFFSET_TABLE)
        self.assertEqual(table.count, 3)
        self.assertEqual(table.targets, OFFSET_CASES)
        self.assertEqual(table.default, BASE + 16)
        for case in OFFSET_CASES:
            self.assertIn(case, program.chunks)

    def test_rldicr_offset_table_targets_discovered_with_toc(self):
        program = discover_functions(
            rldicr_switch_words(0), BASE, [BASE], toc=OFFSET_TOC)
        func = program.functions[0]
        self.assertEqual(len(func.jump_tables), 1)
        table = func.jump_tables[0]
        self.assertEqual(table.table, RLDICR_TABLE)
        self.assertEqual(table.count, 3)
        self.assertEqual(table.targets, RLDICR_CASES)
        self.assertEqual(table.default, RLDICR_DEFAULT)
        for case in RLDICR_CASES:
            self.assertIn(case, program.chunks)


    def test_rlwinm_offset_table_targets_discovered_with_toc(self):
        program = discover_functions(
            rlwinm_switch_words(0), BASE, [BASE], toc=OFFSET_TOC)
        func = program.functions[0]
        self.assertEqual(len(func.jump_tables), 1)
        table = func.jump_tables[0]
        self.assertEqual(table.table, RLWINM_TABLE)
        self.assertEqual(table.count, 3)
        self.assertEqual(table.targets, RLWINM_CASES)
        self.assertEqual(table.default, RLWINM_DEFAULT)
        for case in RLWINM_CASES:
            self.assertIn(case, program.chunks)

    def test_offset_table_without_toc_is_not_guessed(self):
        program = discover_functions(
            offset_switch_words(0), BASE, [BASE])
        self.assertEqual(program.functions[0].jump_tables, ())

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
