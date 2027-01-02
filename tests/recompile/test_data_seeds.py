"""Synthetic data-descriptor function discovery tests.

A function reached only through a function descriptor (OPD) in
data -- an indirect call target no direct branch names -- is
seeded from the descriptor when the code word lands aligned in an
executable range, decodes, and the TOC word matches the known
TOC. Anything weaker is not evidence and seeds nothing. A
descriptor-seeded function whose extent cannot be discovered
cleanly is refused by name instead of failing discovery, because
nothing proves it is reachable; a function also reached by a
direct call from a proven function is proven reachable and still
fails hard. A direct callee of a soft (descriptor or soft-callee)
function is seeded soft itself, recursively, so executing a
descriptor function does not stop at its first callee; an
undiscoverable soft callee is refused by name, not fatal, and an
explicit soft-callee limit refuses further callees by name
instead of seeding without bound. Past the limit the budget is
spent by rank, not address: more distinct soft callers first
(more callers, more likely a real function), address only as
the tie-break, deterministically. An execution-profile seed --
an address a prior run demonstrably reached, supplied as input
data -- is stronger evidence than any soft ranking: it is
seeded proven-reachable with no descriptor needed, overrides a
soft refusal or the soft-callee limit, and hard-fails discovery
if it cannot be discovered, because execution already proved
it reachable. Profile seeding is monotonic under the limit:
profile-proven functions and their direct-callee closure are
exempt from (additive to) the soft-callee limit, the budget
counts only soft-only admissions, and adding profile seeds
never removes a soft function the profile-free run admitted,
while soft-only callees past the limit are still refused by
name. An empty profile changes nothing. No game data.
"""
import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from ppu_functions import (DiscoveryError, discover_functions,  # noqa: E402
                           scan_data_descriptors)

BASE = 0x10000
BLR = (19 << 26) | (20 << 21) | (16 << 1)
NOP = 0x60000000


def addi(rt, ra, imm):
    return (14 << 26) | (rt << 21) | (ra << 16) | (imm & 0xFFFF)


def bl(offset):
    return (18 << 26) | (offset & 0x03FFFFFC) | 1


# Code (indices 0..11), then data at index 16.
MAIN = BASE
HELPER = BASE + 16          # index 4
BAD = BASE + 24             # index 6, unknown instruction
PLAIN = BASE + 40           # index 10, only a plain pointer names it
DATA = BASE + 64            # index 16
TOC = DATA + 0x30
EXEC_RANGES = [(BASE, BASE + 48)]
DATA_RANGES = [(DATA, DATA + 64)]


def make_words(descriptors, main_first=None):
    words = [NOP] * 32
    words[0] = addi(3, 3, 1) if main_first is None else main_first
    words[1] = BLR
    words[4] = addi(3, 3, 7)        # helper
    words[5] = BLR
    words[6] = 0x00000000           # bad: unknown instruction
    words[7] = BLR
    words[10] = addi(3, 3, 9)       # plain-pointer-only target
    words[11] = BLR
    for i, (code, toc) in enumerate(descriptors):
        words[16 + 2 * i] = code
        words[17 + 2 * i] = toc
    return words


class ScanTests(unittest.TestCase):
    def test_descriptor_seeds_only_on_full_evidence(self):
        words = make_words([
            (HELPER, TOC),          # the one real descriptor
            (HELPER + 2, TOC),      # misaligned code
            (DATA, TOC),            # code not in an executable range
            (PLAIN, TOC + 4),       # TOC does not match the known TOC
            (0, TOC),               # null code
            (PLAIN, 0x12345678),    # plain pointer, no descriptor
        ])
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES, toc=TOC)
        self.assertEqual(sorted(seeds), [HELPER])
        self.assertTrue(any("descriptor" in e for e in seeds[HELPER]))

    def test_undecodable_first_instruction_not_seeded(self):
        words = make_words([(BAD, TOC)])
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES, toc=TOC)
        self.assertEqual(seeds, {})

    def test_unknown_toc_requires_toc_word_in_data(self):
        words = make_words([(HELPER, TOC), (PLAIN, MAIN)])
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES)
        self.assertEqual(sorted(seeds), [HELPER])

    def test_stored_vaddr_form_rebased(self):
        # Stored words name vaddrs, load addresses are rebased.
        words = make_words([(HELPER - BASE, TOC - BASE)])
        seeds = scan_data_descriptors(
            words, BASE, EXEC_RANGES, DATA_RANGES, toc=TOC,
            rebase=lambda v: BASE + v if v < 0x1000 else None)
        self.assertEqual(sorted(seeds), [HELPER])


class DiscoveryTests(unittest.TestCase):
    def test_descriptor_function_discovered_bad_one_refused(self):
        words = make_words([(HELPER, TOC), (BAD, TOC)])
        # BAD decodes nowhere, so hand its seed in directly: the
        # scanner would already reject it, discovery must refuse
        # it by name rather than fail the whole program.
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES, toc=TOC)
        seeds[BAD] = ["descriptor at 0x00010048"]
        program = discover_functions(words, BASE, [MAIN],
                                     data_seeds=seeds)
        starts = [f.start for f in program.functions]
        self.assertIn(MAIN, starts)
        self.assertIn(HELPER, starts)
        self.assertNotIn(BAD, starts)
        refused = dict(program.refused_data_seeds)
        self.assertIn(BAD, refused)
        self.assertIn("unknown instruction", refused[BAD])
        helper = [f for f in program.functions if f.start == HELPER][0]
        self.assertTrue(any("descriptor" in e for e in helper.evidence))
        self.assertIn(HELPER, program.chunks)

    def test_call_reached_bad_function_still_fails_hard(self):
        words = make_words([(BAD, TOC)], main_first=bl(BAD - MAIN))
        with self.assertRaises(DiscoveryError):
            discover_functions(words, BASE, [MAIN],
                               data_seeds={BAD: ["descriptor"]})

    def test_soft_callee_discovered_without_descriptor(self):
        # The descriptor-only helper calls PLAIN, which no
        # descriptor names. PLAIN is seeded soft by that call and
        # discovered, so running the helper cannot stop at PLAIN
        # as an unknown pc.
        words = make_words([(HELPER, TOC)])
        words[4] = bl(PLAIN - HELPER)   # helper calls plain
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES, toc=TOC)
        self.assertEqual(sorted(seeds), [HELPER])
        program = discover_functions(words, BASE, [MAIN],
                                     data_seeds=seeds)
        starts = [f.start for f in program.functions]
        self.assertIn(PLAIN, starts)
        self.assertIn(PLAIN, program.chunks)
        self.assertEqual(program.soft_callee_seeds, (PLAIN,))
        self.assertEqual(program.refused_data_seeds, ())
        plain = [f for f in program.functions if f.start == PLAIN][0]
        self.assertTrue(any("soft call from" in e
                            for e in plain.evidence))

    def test_soft_callee_chain_discovered_recursively(self):
        # Descriptor function A calls B, B calls C, neither B nor
        # C has a descriptor: the soft seeding is transitive.
        words = [NOP] * 16
        words[0] = bl(16)       # A calls B at index 4
        words[1] = BLR
        words[4] = bl(16)       # B calls C at index 8
        words[5] = BLR
        words[8] = addi(3, 3, 1)
        words[9] = BLR
        words[12] = BLR         # entry
        program = discover_functions(
            words, BASE, [BASE + 48],
            data_seeds={BASE: ["descriptor"]})
        starts = [f.start for f in program.functions]
        self.assertIn(BASE + 16, starts)
        self.assertIn(BASE + 32, starts)
        self.assertEqual(program.soft_callee_seeds,
                         (BASE + 16, BASE + 32))
        self.assertEqual(program.refused_data_seeds, ())

    def test_undiscoverable_soft_callee_refused_not_fatal(self):
        # The descriptor-only helper calls the bad function, which
        # has no descriptor of its own. It is seeded soft, cannot
        # be discovered, and is refused by name; the helper and
        # the entry stay, and no chunk is invented for it.
        words = make_words([(HELPER, TOC)])
        words[4] = bl(BAD - HELPER)     # helper calls bad
        program = discover_functions(
            words, BASE, [MAIN],
            data_seeds={HELPER: ["descriptor at 0x00010040"]})
        starts = [f.start for f in program.functions]
        self.assertIn(MAIN, starts)
        self.assertIn(HELPER, starts)
        self.assertNotIn(BAD, starts)
        self.assertNotIn(BAD, program.chunks)
        refused = dict(program.refused_data_seeds)
        self.assertIn("unknown instruction", refused[BAD])
        from ppu_dispatch import lift_program
        source = lift_program(words, BASE, [MAIN], program=program)
        self.assertNotIn(f"chunk_{BAD:x}", source)

    def test_soft_callee_promoted_by_proven_caller_hard_fails(self):
        # A is descriptor-only and calls the bad function, so it
        # is first seeded soft. The entry calls MID, and MID calls
        # the bad function too: once MID is proven, the bad
        # function is proven reachable, and its undiscoverable
        # extent fails discovery hard instead of being refused.
        words = [NOP] * 20
        words[0] = bl(48)       # entry calls MID at index 12
        words[1] = BLR
        words[4] = bl(16)       # A at index 4 calls BAD at index 8
        words[5] = BLR
        words[8] = 0x00000000   # bad: unknown instruction
        words[9] = BLR
        words[12] = bl(-16)     # MID calls BAD
        words[13] = BLR
        with self.assertRaises(DiscoveryError) as ctx:
            discover_functions(
                words, BASE, [BASE],
                data_seeds={BASE + 16: ["descriptor"]})
        self.assertIn("unknown instruction", str(ctx.exception))

    def test_soft_closure_terminates_on_cycles(self):
        # A (descriptor) calls B; B calls A and itself. Each
        # address is seeded at most once, so the closure ends
        # with exactly A and B however the calls cycle.
        words = [NOP] * 16
        words[0] = bl(16)       # A calls B at index 4
        words[1] = BLR
        words[4] = bl(-16)      # B calls A
        words[5] = bl(-4)       # B calls itself
        words[6] = BLR
        words[8] = BLR          # entry
        program = discover_functions(
            words, BASE, [BASE + 32],
            data_seeds={BASE: ["descriptor"]})
        starts = [f.start for f in program.functions]
        self.assertEqual(starts.count(BASE), 1)
        self.assertEqual(starts.count(BASE + 16), 1)
        self.assertEqual(program.soft_callee_seeds, (BASE + 16,))
        self.assertEqual(program.refused_data_seeds, ())

    def test_soft_callee_limit_refused_by_name(self):
        # A (descriptor) calls B, B calls C. With a limit of one
        # soft-callee seed, B is seeded and C is refused by name
        # for the limit, not seeded and not fatal; with a limit
        # of zero even B is refused that way.
        words = [NOP] * 16
        words[0] = bl(16)       # A calls B at index 4
        words[1] = BLR
        words[4] = bl(16)       # B calls C at index 8
        words[5] = BLR
        words[8] = addi(3, 3, 1)
        words[9] = BLR
        words[12] = BLR         # entry
        program = discover_functions(
            words, BASE, [BASE + 48],
            data_seeds={BASE: ["descriptor"]}, soft_callee_limit=1)
        starts = [f.start for f in program.functions]
        self.assertIn(BASE + 16, starts)
        self.assertNotIn(BASE + 32, starts)
        self.assertNotIn(BASE + 32, program.chunks)
        refused = dict(program.refused_data_seeds)
        self.assertIn("soft callee limit", refused[BASE + 32])
        program = discover_functions(
            words, BASE, [BASE + 48],
            data_seeds={BASE: ["descriptor"]}, soft_callee_limit=0)
        starts = [f.start for f in program.functions]
        self.assertNotIn(BASE + 16, starts)
        refused = dict(program.refused_data_seeds)
        self.assertIn("soft callee limit", refused[BASE + 16])

    def test_soft_callee_limit_spent_by_caller_count_rank(self):
        # Three descriptor functions call HIGH, only one calls
        # LOW, and LOW sits at the lower address. With a limit
        # of one the budget goes to HIGH, the callee more soft
        # callers name, not to whichever address comes first.
        low, high = BASE + 64, BASE + 80
        words = [NOP] * 24
        words[0] = bl(high - BASE)          # D1 calls high, low
        words[1] = bl(low - (BASE + 4))
        words[2] = BLR
        words[4] = bl(high - (BASE + 16))   # D2 calls high
        words[5] = BLR
        words[8] = bl(high - (BASE + 32))   # D3 calls high
        words[9] = BLR
        words[12] = BLR                     # entry
        words[16] = addi(3, 3, 1)           # low
        words[17] = BLR
        words[20] = addi(3, 3, 2)           # high
        words[21] = BLR
        program = discover_functions(
            words, BASE, [BASE + 48],
            data_seeds={BASE: ["descriptor"],
                        BASE + 16: ["descriptor"],
                        BASE + 32: ["descriptor"]},
            soft_callee_limit=1)
        self.assertEqual(program.soft_callee_seeds, (high,))
        self.assertIn(high, program.chunks)
        self.assertNotIn(low, program.chunks)
        refused = dict(program.refused_data_seeds)
        self.assertIn("soft callee limit", refused[low])
        self.assertIn("1 soft caller", refused[low])

    def test_soft_callee_rank_tie_break_is_deterministic(self):
        # Two callees with one soft caller each: the lower
        # address wins the single slot, and the whole result is
        # identical whatever order the descriptor seeds arrive
        # in and however often discovery runs.
        low, high = BASE + 64, BASE + 80
        words = [NOP] * 24
        words[0] = bl(high - BASE)          # D1 calls high
        words[1] = BLR
        words[4] = bl(low - (BASE + 16))    # D2 calls low
        words[5] = BLR
        words[8] = BLR                      # entry
        words[16] = addi(3, 3, 1)           # low
        words[17] = BLR
        words[20] = addi(3, 3, 2)           # high
        words[21] = BLR
        results = []
        for seeds in ({BASE: ["descriptor"],
                       BASE + 16: ["descriptor"]},
                      {BASE + 16: ["descriptor"],
                       BASE: ["descriptor"]},
                      {BASE: ["descriptor"],
                       BASE + 16: ["descriptor"]}):
            program = discover_functions(
                words, BASE, [BASE + 32], data_seeds=seeds,
                soft_callee_limit=1)
            results.append((program.soft_callee_seeds,
                            program.chunks,
                            program.refused_data_seeds,
                            tuple(f.start
                                  for f in program.functions)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[0][0], (low,))
        refused = dict(results[0][2])
        self.assertIn("soft callee limit", refused[high])

    def test_soft_callee_limit_refusal_names_lowest_ranked(self):
        # Callees with three, two and one soft callers, at
        # descending addresses, and a limit of two: the two
        # higher-ranked are seeded and the refusal names the
        # lowest-ranked callee, with its caller count, by
        # address -- not a higher-ranked one.
        low, mid, top = BASE + 64, BASE + 80, BASE + 96
        words = [NOP] * 28
        words[0] = bl(top - BASE)           # D1 calls all three
        words[1] = bl(mid - (BASE + 4))
        words[2] = bl(low - (BASE + 8))
        words[3] = BLR
        words[4] = bl(top - (BASE + 16))    # D2 calls top, mid
        words[5] = bl(mid - (BASE + 20))
        words[6] = BLR
        words[8] = bl(top - (BASE + 32))    # D3 calls top
        words[9] = BLR
        words[12] = BLR                     # entry
        words[16] = addi(3, 3, 1)           # low, one caller
        words[17] = BLR
        words[20] = addi(3, 3, 2)           # mid, two callers
        words[21] = BLR
        words[24] = addi(3, 3, 3)           # top, three callers
        words[25] = BLR
        program = discover_functions(
            words, BASE, [BASE + 48],
            data_seeds={BASE: ["descriptor"],
                        BASE + 16: ["descriptor"],
                        BASE + 32: ["descriptor"]},
            soft_callee_limit=2)
        self.assertEqual(program.soft_callee_seeds, (mid, top))
        refused = dict(program.refused_data_seeds)
        self.assertEqual(sorted(refused), [low])
        self.assertIn(f"0x{low:08x}", refused[low])
        self.assertIn("soft callee limit 2", refused[low])
        self.assertIn("1 soft caller", refused[low])

    def test_soft_caller_does_not_prove_bad_callee(self):
        # The descriptor-only helper calls the bad function. That
        # proves nothing about entry reachability, so the bad
        # function is refused, not fatal, and the helper stays.
        words = make_words([(HELPER, TOC)])
        words[4] = bl(BAD - HELPER)     # helper calls bad
        program = discover_functions(
            words, BASE, [MAIN],
            data_seeds={HELPER: ["descriptor at 0x00010040"],
                        BAD: ["descriptor at 0x00010048"]})
        starts = [f.start for f in program.functions]
        self.assertIn(HELPER, starts)
        self.assertNotIn(BAD, starts)
        self.assertIn(BAD, dict(program.refused_data_seeds))

    def test_refused_soft_callee_inside_soft_span_is_no_chunk(self):
        # A descriptor-only function calls an undiscoverable
        # callee lying inside its own span. The callee is seeded
        # soft and refused by name; its label must not become a
        # chunk, because no discovered function can execute from
        # it and the lifter would have no owner for it.
        def b(offset):
            return (18 << 26) | (offset & 0x03FFFFFC)
        words = [NOP] * 16
        words[0] = bl(16)       # soft function calls index 4
        words[1] = b(20)        # then branches over it to index 6
        words[4] = 0x00000000   # callee: unknown instruction
        words[5] = BLR
        words[6] = addi(3, 3, 1)
        words[7] = BLR
        words[8] = BLR          # entry
        program = discover_functions(
            words, BASE, [BASE + 32],
            data_seeds={BASE: ["descriptor"]})
        self.assertIn(BASE + 16, dict(program.refused_data_seeds))
        self.assertNotIn(BASE + 16, program.chunks)
        owned = set()
        for func in program.functions:
            owned.update(func.reachable)
        self.assertTrue(set(program.chunks) <= owned)
        from ppu_dispatch import lift_program
        source = lift_program(words, BASE, [BASE + 32],
                              program=program)
        self.assertIn("chunk_10000", source)
        self.assertNotIn("chunk_10010", source)

    def test_data_seed_at_entry_merges_evidence(self):
        words = make_words([(MAIN, TOC)])
        seeds = scan_data_descriptors(words, BASE, EXEC_RANGES,
                                      DATA_RANGES, toc=TOC)
        program = discover_functions(words, BASE, [MAIN],
                                     data_seeds=seeds)
        main = [f for f in program.functions if f.start == MAIN]
        self.assertEqual(len(main), 1)
        self.assertIn("entry point", main[0].evidence)
        self.assertTrue(any("descriptor" in e
                            for e in main[0].evidence))
        self.assertEqual(program.refused_data_seeds, ())


class ProfileSeedTests(unittest.TestCase):
    def test_profile_seed_discovered_without_descriptor(self):
        # PLAIN is named by nothing static; a prior run reached
        # it, so the profile alone seeds it proven-reachable.
        words = make_words([])
        program = discover_functions(words, BASE, [MAIN],
                                     profile_seeds=[PLAIN])
        starts = [f.start for f in program.functions]
        self.assertIn(PLAIN, starts)
        self.assertIn(PLAIN, program.chunks)
        self.assertEqual(program.profile_seeds, (PLAIN,))
        self.assertEqual(program.refused_data_seeds, ())
        plain = [f for f in program.functions if f.start == PLAIN][0]
        self.assertTrue(any("profile" in e for e in plain.evidence))

    def test_undiscoverable_profile_seed_hard_fails(self):
        # Execution proved reachability, so an extent that cannot
        # be discovered is a hard error, never a soft refusal --
        # even when a descriptor also names the address, and
        # likewise for a profile address outside the image or at
        # an import entry.
        words = make_words([(BAD, TOC)])
        with self.assertRaises(DiscoveryError):
            discover_functions(words, BASE, [MAIN],
                               data_seeds={BAD: ["descriptor"]},
                               profile_seeds=[BAD])
        with self.assertRaises(DiscoveryError):
            discover_functions(words, BASE, [MAIN],
                               profile_seeds=[BASE + 0x1000])
        with self.assertRaises(DiscoveryError):
            discover_functions(words, BASE, [MAIN],
                               external_entries=[PLAIN],
                               profile_seeds=[PLAIN])

    def test_profile_seed_overrides_soft_limit(self):
        # The descriptor-only helper calls PLAIN; with a soft
        # limit of zero PLAIN would be refused by name, but the
        # profile proves it was reached, so it is discovered and
        # no refusal is recorded for it.
        words = make_words([(HELPER, TOC)])
        words[4] = bl(PLAIN - HELPER)   # helper calls plain
        program = discover_functions(
            words, BASE, [MAIN],
            data_seeds={HELPER: ["descriptor"]},
            soft_callee_limit=0, profile_seeds=[PLAIN])
        self.assertIn(PLAIN, [f.start for f in program.functions])
        self.assertIn(PLAIN, program.chunks)
        self.assertNotIn(PLAIN, dict(program.refused_data_seeds))
        self.assertEqual(program.soft_callee_seeds, ())

    def make_monotonic_words(self):
        # Entry at 0. Descriptor D at 4 calls A at 20 and C at
        # 28; descriptor S at 8 calls R at 16; profile seed P
        # at 12 calls Q at 24, and Q calls R, so R is in the
        # profile direct-callee closure but is first seeded
        # soft through S, before the profile chain reaches it.
        words = [NOP] * 32
        words[0] = BLR                      # entry
        words[4] = bl((BASE + 80) - (BASE + 16))    # D calls A
        words[5] = bl((BASE + 112) - (BASE + 20))   # D calls C
        words[6] = BLR
        words[8] = bl((BASE + 64) - (BASE + 32))    # S calls R
        words[9] = BLR
        words[12] = bl((BASE + 96) - (BASE + 48))   # P calls Q
        words[13] = BLR
        words[16] = addi(3, 3, 1)           # R
        words[17] = BLR
        words[20] = addi(3, 3, 2)           # A
        words[21] = BLR
        words[24] = bl((BASE + 64) - (BASE + 96))   # Q calls R
        words[25] = BLR
        words[28] = addi(3, 3, 3)           # C
        words[29] = BLR
        seeds = {BASE + 16: ["descriptor"],     # D
                 BASE + 32: ["descriptor"]}     # S
        return words, seeds

    def test_profile_seed_preserves_prior_admitted_set(self):
        # Limit two, no profile: R and A win the soft budget
        # and C is refused. Adding the profile seed P must not
        # remove either admitted function; R joins the profile
        # closure and stops counting against the budget, so C
        # is admitted on top instead of displacing anyone.
        words, seeds = self.make_monotonic_words()
        baseline = discover_functions(
            words, BASE, [BASE], data_seeds=seeds,
            soft_callee_limit=2)
        self.assertEqual(baseline.soft_callee_seeds,
                         (BASE + 64, BASE + 80))
        self.assertIn(BASE + 112,
                      dict(baseline.refused_data_seeds))
        program = discover_functions(
            words, BASE, [BASE], data_seeds=seeds,
            soft_callee_limit=2, profile_seeds=[BASE + 48])
        starts = {f.start for f in program.functions}
        self.assertTrue(
            {f.start for f in baseline.functions} <= starts)
        self.assertTrue(set(baseline.chunks) <= set(program.chunks))
        self.assertIn(BASE + 112, starts)
        self.assertIn(BASE + 112, program.chunks)
        self.assertEqual(program.refused_data_seeds, ())

    def test_profile_closure_beyond_limit_admitted(self):
        # Limit one: R is seeded soft through S before the
        # profile chain P -> Q -> R proves it, but as profile
        # closure it is exempt from the limit, so the single
        # soft-only slot still admits A. Total seeded soft
        # callees exceed the limit by the closure member.
        words, seeds = self.make_monotonic_words()
        program = discover_functions(
            words, BASE, [BASE], data_seeds=seeds,
            soft_callee_limit=1, profile_seeds=[BASE + 48])
        starts = [f.start for f in program.functions]
        self.assertIn(BASE + 64, starts)    # R, profile closure
        self.assertIn(BASE + 80, starts)    # A, the soft-only slot
        self.assertIn(BASE + 64, program.chunks)
        self.assertIn(BASE + 80, program.chunks)
        self.assertEqual(program.soft_callee_seeds,
                         (BASE + 64, BASE + 80))
        self.assertNotIn(BASE + 80,
                         dict(program.refused_data_seeds))

    def test_soft_only_still_capped_and_refused_by_name(self):
        # Same limit-one profile run: C is soft-only, past the
        # one soft-only slot A took, so it is still refused by
        # name for the limit and gets no chunk, even though
        # the profile closure was admitted beyond the limit.
        words, seeds = self.make_monotonic_words()
        program = discover_functions(
            words, BASE, [BASE], data_seeds=seeds,
            soft_callee_limit=1, profile_seeds=[BASE + 48])
        starts = [f.start for f in program.functions]
        self.assertNotIn(BASE + 112, starts)
        self.assertNotIn(BASE + 112, program.chunks)
        refused = dict(program.refused_data_seeds)
        self.assertIn("soft callee limit 1", refused[BASE + 112])
        self.assertIn(f"0x{BASE + 112:08x}", refused[BASE + 112])

    def test_empty_profile_unchanged(self):
        words = make_words([(HELPER, TOC)])
        words[4] = bl(PLAIN - HELPER)
        plain = discover_functions(
            words, BASE, [MAIN],
            data_seeds={HELPER: ["descriptor"]},
            soft_callee_limit=0)
        empty = discover_functions(
            words, BASE, [MAIN],
            data_seeds={HELPER: ["descriptor"]},
            soft_callee_limit=0, profile_seeds=[])
        for program in (plain, empty):
            self.assertEqual(program.profile_seeds, ())
        self.assertEqual(
            [(f.start, f.end, f.evidence) for f in plain.functions],
            [(f.start, f.end, f.evidence) for f in empty.functions])
        self.assertEqual(plain.chunks, empty.chunks)
        self.assertEqual(plain.refused_data_seeds,
                         empty.refused_data_seeds)
        self.assertEqual(plain.soft_callee_seeds,
                         empty.soft_callee_seeds)


class PipelineTests(unittest.TestCase):
    def test_pipeline_seeds_descriptor_only_helper(self):
        from test_pipeline import BASE as PIPE_BASE, build
        import pipeline
        # main returns at once; the helper at offset 36 is named
        # only by a descriptor in the data segment. The entry
        # descriptor gives the known TOC the scan must match.
        words = [BLR] + [NOP] * 8 + [addi(3, 3, 5), BLR] + [NOP] * 5
        data = bytearray(build(relocations=[], words=words,
                               entry=0x1000))
        struct.pack_into(">II", data, 0x2000, 0, 0x1000)
        struct.pack_into(">II", data, 0x2008, 36, 0x1000)
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=PIPE_BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertIn((PIPE_BASE + 36, PIPE_BASE + 44),
                      result["functions"])
        self.assertGreaterEqual(result["data_seeds"], 1)
        self.assertEqual(result["refused_data_seeds"], [])

    def test_pipeline_seeds_soft_callee_of_descriptor_helper(self):
        from test_pipeline import BASE as PIPE_BASE, build
        import pipeline
        # main returns at once; the helper at offset 36 is named
        # only by a descriptor and calls the callee at offset 48,
        # which no descriptor names. The callee is discovered as
        # a soft seed through the whole pipeline.
        words = [BLR] + [NOP] * 8 + [bl(12), BLR, NOP,
                                     addi(3, 3, 5), BLR] + [NOP] * 2
        data = bytearray(build(relocations=[], words=words,
                               entry=0x1000))
        struct.pack_into(">II", data, 0x2000, 0, 0x1000)
        struct.pack_into(">II", data, 0x2008, 36, 0x1000)
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=PIPE_BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertIn((PIPE_BASE + 36, PIPE_BASE + 44),
                      result["functions"])
        self.assertIn((PIPE_BASE + 48, PIPE_BASE + 56),
                      result["functions"])
        self.assertIn(PIPE_BASE + 48, result["chunks"])
        self.assertEqual(result["soft_callee_seeds"], 1)
        self.assertEqual(result["refused_data_seeds"], [])
        # An explicit limit of zero refuses the callee by name
        # through the pipeline instead of seeding it.
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=PIPE_BASE,
                                       soft_callee_limit=0)
        self.assertEqual(result["stage"], "done")
        self.assertNotIn(PIPE_BASE + 48, result["chunks"])
        self.assertEqual(result["soft_callee_seeds"], 0)
        refused = dict(result["refused_data_seeds"])
        self.assertIn("soft callee limit",
                      refused[PIPE_BASE + 48])

    def test_pipeline_default_seeds_whole_soft_callee_chain(self):
        from test_pipeline import BASE as PIPE_BASE, build
        import pipeline
        # One descriptor seed whose helper calls a callee that
        # calls another: two soft-callee seeds from one
        # descriptor. The pipeline default seeds the whole
        # evidence chain in one cycle instead of refusing the
        # second callee by an arbitrary per-descriptor bound;
        # an explicit limit still bounds it by name.
        words = [BLR] + [NOP] * 8 + [bl(12), BLR, NOP,
                                     bl(8), BLR,
                                     addi(3, 3, 5), BLR]
        data = bytearray(build(relocations=[], words=words, entry=0))
        struct.pack_into(">II", data, 0x2000, 36, 0x1000)
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=PIPE_BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertEqual(result["data_seeds"], 1)
        self.assertIn(PIPE_BASE + 48, result["chunks"])
        self.assertIn(PIPE_BASE + 56, result["chunks"])
        self.assertEqual(result["soft_callee_seeds"], 2)
        self.assertEqual(result["refused_data_seeds"], [])
        result = pipeline.run_pipeline(bytes(data), capacity=0x2000,
                                       base=PIPE_BASE,
                                       soft_callee_limit=1)
        self.assertEqual(result["stage"], "done")
        self.assertEqual(result["soft_callee_seeds"], 1)
        refused = dict(result["refused_data_seeds"])
        self.assertEqual(len(refused), 1)
        self.assertIn("soft callee limit",
                      next(iter(refused.values())))

    def test_pipeline_profile_seed_without_descriptor(self):
        from test_pipeline import BASE as PIPE_BASE, build
        import pipeline
        # main returns at once; the helper at offset 36 has no
        # descriptor and no caller, only a profile seed naming
        # it as reached by a prior run.
        words = [BLR] + [NOP] * 8 + [addi(3, 3, 5), BLR] + [NOP] * 5
        data = bytearray(build(relocations=[], words=words,
                               entry=0x1000))
        struct.pack_into(">II", data, 0x2000, 0, 0x1000)
        result = pipeline.run_pipeline(
            bytes(data), capacity=0x2000, base=PIPE_BASE,
            profile_seeds=[PIPE_BASE + 36])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertIn((PIPE_BASE + 36, PIPE_BASE + 44),
                      result["functions"])
        self.assertIn(PIPE_BASE + 36, result["chunks"])
        self.assertEqual(result["profile_seeds"], 1)
        # An undiscoverable profile seed stops the pipeline at
        # the discover stage, named, with no source.
        result = pipeline.run_pipeline(
            bytes(data), capacity=0x2000, base=PIPE_BASE,
            profile_seeds=[PIPE_BASE + 0x8000])
        self.assertEqual(result["stage"], "discover")
        self.assertTrue(result["errors"])
        self.assertIsNone(result["source"])


if __name__ == "__main__":
    unittest.main()
