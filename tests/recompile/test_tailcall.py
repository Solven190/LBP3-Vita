"""Synthetic self-recursion and direct tail-call tests.

Generated C++ is compiled with -Werror and compared against the
reference interpreter in test_dispatch. No game data.
"""
import unittest

from test_dispatch import (BASE, BLR, NOP, b_insn, bc, d, mflr, mtlr,
                           reference, run_generated, x)
from ppu_functions import DiscoveryError, discover_functions


def cmpi(ra, imm):
    # cmpi bf=0, l=1, ra, imm
    return (11 << 26) | (1 << 21) | (ra << 16) | (imm & 0xFFFF)


def ds(op, rt, disp, ra):
    return (op << 26) | (rt << 21) | (ra << 16) | (disp & 0xFFFC)


BEQ = lambda offset: bc(12, 2, offset)  # noqa: E731

# main: r1 = 64; r3 = 4; call sum; return
# sum(n): if n == 0 return 0; return n + sum(n - 1), lr saved on stack
RECURSION_WORDS = [
    mflr(6),                   # 0 main
    d(14, 1, 0, 64),
    d(14, 3, 0, 4),
    b_insn(12, lk=1),          # call sum at index 6
    mtlr(6),
    BLR,
    cmpi(3, 0),                # 6 sum
    BEQ(52),                   # to done at index 20
    mflr(7),
    ds(62, 7, -8, 1),          # std lr, -8(r1)
    ds(62, 3, -16, 1),         # std n, -16(r1)
    d(14, 1, 1, -16),
    d(14, 3, 3, -1),
    b_insn(-28, lk=1),         # call sum itself
    d(14, 1, 1, 16),
    ds(58, 7, -8, 1),          # ld lr, -8(r1)
    ds(58, 4, -16, 1),         # ld n, -16(r1)
    mtlr(7),
    x(266, 3, 3, 4),           # r3 += n
    BLR,
    d(14, 3, 0, 0),            # 20 done
    BLR,
]

# wrapper tail-calls helper; main calls wrapper, then helper directly.
# helper is only seeded by main's direct call, discovered after wrapper
# when wrapper is listed first: boundaries must not depend on order.
TAIL_WORDS = [
    d(14, 3, 3, 1),            # 0 wrapper
    b_insn(32),                # tail call helper at index 9
    NOP,
    mflr(6),                   # 3 main
    d(14, 3, 0, 40),
    b_insn(-20, lk=1),         # call wrapper
    b_insn(12, lk=1),          # call helper at index 9
    mtlr(6),
    BLR,
    d(14, 3, 3, 1),            # 9 helper
    BLR,
]

# f1 and f2 both tail-branch to one shared tail; main calls both.
SHARED_WORDS = [
    d(14, 3, 3, 1),            # 0 f1
    b_insn(36),                # to shared tail at index 10
    d(14, 3, 3, 2),            # 2 f2
    b_insn(28),                # to shared tail at index 10
    mflr(6),                   # 4 main
    d(14, 3, 0, 40),
    b_insn(-24, lk=1),         # call f1
    b_insn(-20, lk=1),         # call f2
    mtlr(6),
    BLR,
    d(14, 3, 3, 10),           # 10 shared tail
    BLR,
]

# wrapper conditionally tail-calls helper, known as an entry point.
COND_TAIL_WORDS = [
    mflr(6),                   # 0 main
    d(14, 3, 0, 0),
    b_insn(16, lk=1),          # call wrapper at index 6
    mtlr(6),
    BLR,
    NOP,
    cmpi(3, 0),                # 6 wrapper
    BEQ(16),                   # tail call helper at index 11
    d(14, 3, 0, 1),
    BLR,
    NOP,
    d(14, 3, 3, 41),           # 11 helper
    BLR,
]


class TailCallTests(unittest.TestCase):
    def compare(self, words, entry, entries):
        want_gpr, want_pc, want_lr, want_ctr = reference(words, entry)
        known = [e for e in entries if e != entry]
        got, tail = run_generated(words, entry, known)
        for i in range(8):
            self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i], f"gpr{i}")
        self.assertIn(f"pc={want_pc} lr={want_lr} ctr={want_ctr} "
                      "trapped=0", tail)
        return got

    def test_self_recursion_bounded_depth(self):
        program = discover_functions(RECURSION_WORDS, BASE, [BASE])
        self.assertEqual(
            [(f.start, f.end) for f in program.functions],
            [(BASE, BASE + 24), (BASE + 24, BASE + 88)])
        self.assertTrue(any("call from" in e
                            for e in program.functions[1].evidence))
        got = self.compare(RECURSION_WORDS, BASE, [BASE])
        self.assertEqual(int(got["gpr3"]), 10)

    def test_direct_tail_call_late_seed(self):
        entries = [BASE, BASE + 12]
        program = discover_functions(TAIL_WORDS, BASE, entries)
        self.assertEqual(
            [(f.start, f.end) for f in program.functions],
            [(BASE, BASE + 8), (BASE + 12, BASE + 36),
             (BASE + 36, BASE + 44)])
        wrapper = program.functions[0]
        self.assertEqual(wrapper.tail_calls, frozenset({BASE + 36}))
        got = self.compare(TAIL_WORDS, BASE + 12, entries)
        self.assertEqual(int(got["gpr3"]), 43)

    def test_shared_tail_is_its_own_function(self):
        entries = [BASE, BASE + 8, BASE + 16]
        program = discover_functions(SHARED_WORDS, BASE, entries)
        self.assertEqual(
            [(f.start, f.end) for f in program.functions],
            [(BASE, BASE + 8), (BASE + 8, BASE + 16),
             (BASE + 16, BASE + 40), (BASE + 40, BASE + 48)])
        self.assertEqual(program.functions[0].tail_calls,
                         frozenset({BASE + 40}))
        self.assertEqual(program.functions[1].tail_calls,
                         frozenset({BASE + 40}))
        self.assertTrue(any("shared tail" in e
                            for e in program.functions[3].evidence))
        got = self.compare(SHARED_WORDS, BASE + 16, entries)
        self.assertEqual(int(got["gpr3"]), 63)

    def test_conditional_tail_call_to_known_entry(self):
        entries = [BASE, BASE + 44]
        program = discover_functions(COND_TAIL_WORDS, BASE, entries)
        wrapper = next(f for f in program.functions
                       if f.start == BASE + 24)
        self.assertEqual(wrapper.tail_calls, frozenset({BASE + 44}))
        self.assertIn(BASE + 36, wrapper.reachable)
        got = self.compare(COND_TAIL_WORDS, BASE, entries)
        self.assertEqual(int(got["gpr3"]), 41)

    def test_self_tail_recursion(self):
        # count(n): if n == 0 return; r4 += 1; tail-branch to itself
        words = [
            mflr(6),               # 0 main
            d(14, 3, 0, 3),
            b_insn(16, lk=1),      # call count at index 6
            mtlr(6),
            BLR,
            NOP,
            cmpi(3, 0),            # 6 count
            BEQ(16),               # to done at index 11
            d(14, 3, 3, -1),
            d(14, 4, 4, 1),
            b_insn(-16),           # tail-branch to count itself
            BLR,                   # 11 done
        ]
        program = discover_functions(words, BASE, [BASE])
        self.assertEqual(len(program.functions), 2)
        got = self.compare(words, BASE, [BASE])
        self.assertEqual(int(got["gpr4"]), 3)

    def test_fallthrough_into_known_function_is_tail_call(self):
        # An entry that falls through into the next function,
        # which is also called directly: the fallthrough is a
        # tail call, the functions do not merge or overlap.
        words = [
            mflr(6),               # 0 main
            d(14, 3, 0, 40),
            b_insn(16, lk=1),      # call entry at index 6
            b_insn(24, lk=1),      # call helper at index 9
            mtlr(6),
            BLR,
            d(14, 3, 3, 1),        # 6 entry, falls through
            NOP,
            NOP,
            d(14, 3, 3, 1),        # 9 helper
            BLR,
        ]
        program = discover_functions(words, BASE, [BASE])
        self.assertEqual(
            [(f.start, f.end) for f in program.functions],
            [(BASE, BASE + 24), (BASE + 24, BASE + 36),
             (BASE + 36, BASE + 44)])
        entry = program.functions[1]
        self.assertEqual(entry.tail_calls, frozenset({BASE + 36}))
        got = self.compare(words, BASE, [BASE])
        self.assertEqual(int(got["gpr3"]), 43)

    def test_branch_into_middle_shares_tail_chunk(self):
        # A branch into another function's middle is an alternate
        # entry to its tail: the shared instructions form one
        # chunk, dispatched by pc, not duplicated or guessed.
        words = [
            mflr(6),               # 0 main
            d(14, 3, 0, 40),
            b_insn(16, lk=1),      # call wrapper at index 6
            mtlr(6),
            BLR,
            NOP,
            b_insn(12),            # 6 wrapper: branch to index 9
            NOP,
            d(14, 3, 3, 1),        # 8 helper
            d(14, 3, 3, 2),        # 9 shared tail
            BLR,
        ]
        program = discover_functions(words, BASE, [BASE, BASE + 32])
        self.assertIn(BASE + 36, program.chunks)
        got = self.compare(words, BASE, [BASE, BASE + 32])
        self.assertEqual(int(got["gpr3"]), 42)

    def test_cold_block_after_other_function(self):
        # A function's cold block may sit after another function,
        # so extents overlap in range while reachable sets stay
        # disjoint. Chunks lift only to the next chunk boundary.
        words = [
            mflr(6),               # 0 main
            d(14, 3, 0, 40),
            b_insn(28, lk=1),      # call helper at index 9
            cmpi(3, 42),
            BEQ(32),               # to cold block at index 12
            d(14, 3, 3, 1),
            mtlr(6),               # 6
            BLR,
            NOP,
            d(14, 3, 3, 2),        # 9 helper
            BLR,
            NOP,
            d(14, 3, 3, 3),        # 12 cold block
            b_insn(-28),           # back to index 6
        ]
        program = discover_functions(words, BASE, [BASE])
        main = next(f for f in program.functions if f.seed == BASE)
        helper = next(f for f in program.functions
                      if f.seed == BASE + 36)
        self.assertLess(helper.start, main.end)
        self.assertFalse(main.reachable & helper.reachable)
        got = self.compare(words, BASE, [BASE])
        self.assertEqual(int(got["gpr3"]), 45)


if __name__ == "__main__":
    unittest.main()
