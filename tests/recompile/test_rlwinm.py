"""Synthetic rlwinm decode/lift tests and rlwinm-scaled jump tables.

rlwinm is the other index-scaling shape in jump tables (slwi by 2).
Generated C++ is compiled with -Werror and compared against the
reference interpreters in test_ppu and test_dispatch. No game data.
"""
import unittest

from test_ppu import BASE, BLR, d, reference, run_generated
from test_dispatch import reference as dispatch_reference
from test_dispatch import run_generated as dispatch_generated
from test_jumptable import CASES, DEFAULT, TABLE, switch_words
from ppu_decode import UnknownInstruction, decode
from ppu_functions import discover_functions

ALL64 = (1 << 64) - 1


def rlwinm(rs, ra, sh, mb, me, rc=0):
    # M-form: opcode 21, RS, RA, SH, MB, ME, Rc.
    return ((21 << 26) | (rs << 21) | (ra << 16) | (sh << 11)
            | (mb << 6) | (me << 1) | rc)


class RlwinmTests(unittest.TestCase):
    def compare(self, words, gpr):
        want_gpr, want_cr, want_lr, want_ctr, want_trap, _ = \
            reference(words, gpr, bytes(64))
        got, tail = run_generated(words, gpr, bytes(64))
        for i in range(16):
            self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i], f"gpr{i}")
        for i in range(8):
            self.assertEqual(int(got[f"cr{i}"]), want_cr[i], f"cr{i}")
        self.assertIn(f"lr={want_lr} ctr={want_ctr} "
                      f"trapped={1 if want_trap else 0}", tail)
        return got

    def test_decode_fields_and_unsupported_rotate_forms(self):
        ins = decode(rlwinm(3, 5, 2, 0, 29), BASE)
        self.assertEqual(ins.mnemonic, "rlwinm")
        # rt is always the written register, ra the source.
        self.assertEqual(ins.ops, {"rt": 5, "ra": 3, "sh": 2,
                                   "mb": 0, "me": 29})
        self.assertEqual(decode(rlwinm(3, 5, 2, 0, 29, rc=1),
                                BASE).mnemonic, "rlwinm.")
        # Neighbouring rotate forms rlwimi (20), rlwnm (23) and
        # rld* (30) are decoded in test_ppu64; a reserved MD xo
        # under opcode 30 stays unknown, named by word.
        for op in (30,):
            word = (op << 26) | (3 << 21) | (5 << 16) | (5 << 2)
            with self.assertRaises(UnknownInstruction):
                decode(word, BASE + 8)
        for op in ():
            word = (op << 26) | (3 << 21) | (5 << 16)
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_rotate_and_mask_boundaries(self):
        gpr = [0] * 16
        gpr[3] = 0x80000001
        gpr[4] = ALL64          # destination preset: upper half zeroed
        words = [
            rlwinm(3, 4, 1, 0, 31),    # rotl 1: 0x00000003
            rlwinm(3, 5, 31, 0, 31),   # rotl 31: 0xc0000000
            rlwinm(3, 6, 0, 0, 31),    # identity: 0x80000001
            rlwinm(3, 7, 0, 8, 15),    # extract bits 8..15: 0
            d(14, 8, 0, 2),            # index 2
            rlwinm(8, 9, 2, 0, 29),    # slwi by 2: 8
            rlwinm(3, 3, 4, 0, 31),    # same source and destination
            BLR,
        ]
        got = self.compare(words, gpr)
        self.assertEqual(int(got["gpr4"]), 0x00000003)
        self.assertEqual(int(got["gpr5"]), 0xC0000000)
        self.assertEqual(int(got["gpr9"]), 8)
        self.assertEqual(int(got["gpr3"]), 0x00000018)

    def test_wrap_mask_zero_and_all_bits(self):
        gpr = [0] * 16
        gpr[3] = ALL64
        words = [
            rlwinm(3, 4, 0, 28, 3),    # wrap mask: 0xf000000f
            rlwinm(3, 5, 2, 0, 29),    # slwi all bits: 0xfffffffc
            rlwinm(3, 6, 0, 0, 0),     # single top bit
            rlwinm(3, 7, 0, 31, 31),   # single bottom bit
            d(14, 8, 0, 0),
            rlwinm(8, 9, 17, 0, 31),   # zero stays zero
            BLR,
        ]
        got = self.compare(words, gpr)
        self.assertEqual(int(got["gpr4"]), 0xF000000F)
        self.assertEqual(int(got["gpr5"]), 0xFFFFFFFC)
        self.assertEqual(int(got["gpr9"]), 0)

    def test_record_sets_cr0_from_32_bit_result(self):
        # Negative, zero and positive 32-bit results; the last one
        # wins, so run each sign on its own.
        for value, want_cr0 in ((0x80000000, -1), (0, 0), (7, 1)):
            with self.subTest(value=value):
                gpr = [0] * 16
                gpr[3] = value
                words = [rlwinm(3, 4, 0, 0, 31, rc=1), BLR]
                got = self.compare(words, gpr)
                self.assertEqual(int(got["cr0"]), want_cr0)
                self.assertEqual(int(got["gpr4"]), value)


class RlwinmJumpTableTests(unittest.TestCase):
    def rlwinm_switch(self, index, scale=None):
        words = switch_words(index)
        # Replace mulli r5, r3, 4 with rlwinm r5, r3, 2, 0, 29.
        words[6] = scale if scale is not None else rlwinm(3, 5, 2, 0, 29)
        return words

    def test_table_discovered_and_cases_run(self):
        program = discover_functions(self.rlwinm_switch(0), BASE, [BASE])
        func = program.functions[0]
        self.assertEqual(len(func.jump_tables), 1)
        table = func.jump_tables[0]
        self.assertEqual((table.site, table.table, table.count),
                         (BASE + 8, TABLE, 3))
        self.assertEqual(table.targets, CASES)
        self.assertEqual(table.default, DEFAULT)
        for index, want in ((0, 10), (1, 20), (2, 30), (3, 99),
                            (99, 99)):
            with self.subTest(index=index):
                words = self.rlwinm_switch(index)
                want_gpr, want_pc, want_lr, want_ctr = \
                    dispatch_reference(words, BASE, memory_image=True)
                got, tail = dispatch_generated(words, BASE,
                                               memory_image=True)
                for i in range(8):
                    self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i],
                                     f"gpr{i}")
                self.assertIn(f"pc={want_pc} lr={want_lr} "
                              f"ctr={want_ctr} trapped=0", tail)
                self.assertEqual(int(got["gpr3"]), want)

    def test_wrong_scale_shape_is_not_guessed(self):
        # rlwinm without the slwi mask, and rlwinm. with record: the
        # documented pattern does not match, so no table is recorded
        # and the case address traps by name.
        for scale in (rlwinm(3, 5, 2, 0, 31),
                      rlwinm(3, 5, 3, 0, 28),
                      rlwinm(3, 5, 2, 0, 29, rc=1)):
            with self.subTest(scale=hex(scale)):
                words = self.rlwinm_switch(1, scale=scale)
                program = discover_functions(words, BASE, [BASE])
                self.assertEqual(program.functions[0].jump_tables, ())
                _, tail = dispatch_generated(words, BASE,
                                             memory_image=True)
                self.assertIn("trapped=1", tail)
                self.assertIn("trap_reason=unknown_pc", tail)


if __name__ == "__main__":
    unittest.main()
