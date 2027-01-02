"""Synthetic PPU 64-bit group tests: update forms, rld*, carry family.

These are the forms the real entry code needs first (stdu at the
fourth instruction) and their documented neighbours, ranked by the
first real scan. Generated C++ is compiled with -Werror and compared
against values computed independently here. No game data.
"""
import struct
import unittest

from test_ppu import BASE, BLR, run_generated, x
from ppu_decode import UnknownInstruction, decode

MASK = (1 << 64) - 1


def ds(op, rt, ra, disp, xo):
    return (op << 26) | (rt << 21) | (ra << 16) | (disp & 0xFFFC) | xo


def md(rs, ra, sh, mb, xo, rc=0):
    # MD form: mask low five bits at 6..10, high bit at bit 5;
    # shift low five bits at 11..15, high bit at bit 1.
    return ((30 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11)
            | ((mb & 31) << 6) | ((mb >> 5) << 5) | (xo << 2)
            | ((sh >> 5) << 1) | rc)


def mds(rs, ra, rb, mb, xo, rc=0):
    return ((30 << 26) | (rs << 21) | (ra << 16) | (rb << 11)
            | ((mb & 31) << 6) | ((mb >> 5) << 5) | (xo << 1) | rc)


def d(op, rt, ra, imm):
    return (op << 26) | (rt << 21) | (ra << 16) | (imm & 0xFFFF)


def rotl(v, sh):
    sh &= 63
    return ((v << sh) | (v >> ((64 - sh) & 63))) & MASK


def mask64(mb, me):
    out = 0
    for bit in range(64):
        inside = mb <= bit <= me if mb <= me else bit >= mb or bit <= me
        if inside:
            out |= 1 << (63 - bit)
    return out


class Ppu64Tests(unittest.TestCase):
    def run_words(self, words, gpr, memory=bytes(128)):
        return run_generated(words, gpr, memory)

    def test_decode_forms_and_unknown_neighbours(self):
        self.assertEqual(decode(ds(62, 1, 1, -64, 1), BASE).mnemonic,
                         "stdu")
        self.assertEqual(decode(ds(58, 3, 4, 16, 1), BASE).mnemonic,
                         "ldu")
        self.assertEqual(decode(ds(58, 3, 4, 16, 0), BASE).mnemonic, "ld")
        # lwa (xo 2) and the reserved xo 3 stay unknown.
        for word in (ds(58, 3, 4, 16, 2), ds(62, 3, 4, 16, 3)):
            with self.assertRaises(UnknownInstruction):
                decode(word, BASE)
        ins = decode(md(4, 3, 40, 24, 0), BASE)
        self.assertEqual((ins.mnemonic, ins.ops["rt"], ins.ops["ra"],
                          ins.ops["sh"], ins.ops["mb"]),
                         ("rldicl", 3, 4, 40, 24))
        self.assertEqual(decode(md(4, 3, 1, 62, 1, rc=1), BASE).mnemonic,
                         "rldicr.")
        self.assertEqual(decode(md(4, 3, 1, 62, 2), BASE).mnemonic,
                         "rldic")
        self.assertEqual(decode(md(4, 3, 1, 62, 3), BASE).mnemonic,
                         "rldimi")
        self.assertEqual(decode(mds(4, 3, 5, 0, 8), BASE).mnemonic,
                         "rldcl")
        self.assertEqual(decode(mds(4, 3, 5, 63, 9), BASE).mnemonic,
                         "rldcr")
        # Reserved MD xo values stay unknown.
        for xo in (5, 6, 7):
            with self.assertRaises(UnknownInstruction):
                decode(md(4, 3, 1, 0, xo), BASE)
        for xo, name in ((10, "addc"), (8, "subfc"), (138, "adde"),
                         (136, "subfe"), (202, "addze"), (200, "subfze"),
                         (234, "addme"), (232, "subfme")):
            rb = 0 if name in ("addze", "subfze", "addme", "subfme") else 4
            self.assertEqual(decode(x(xo, 5, 3, rb), BASE).mnemonic, name)
            # OE forms stay unknown: XER overflow is not modelled.
            with self.assertRaises(UnknownInstruction):
                decode(x(xo + 512, 5, 3, 4), BASE)
        self.assertEqual(decode(d(12, 5, 3, -1), BASE).mnemonic, "addic")
        self.assertEqual(decode(d(13, 5, 3, -1), BASE).mnemonic, "addic.")
        self.assertEqual(decode(d(8, 5, 3, -1), BASE).mnemonic, "subfic")
        # sc (system call, opcode 17) decodes; reserved bits reject.
        self.assertEqual(decode(0x44000002, BASE).mnemonic, "sc")
        with self.assertRaises(UnknownInstruction):
            decode(0x44000003, BASE)
        # srawi/sradi: source rs, destination ra, shift immediate.
        ins = decode(x(824, 3, 5, 31), BASE)
        self.assertEqual((ins.mnemonic, ins.ops),
                         ("srawi", {"rt": 5, "ra": 3, "sh": 31}))
        ins = decode((31 << 26) | (3 << 21) | (5 << 16) | (8 << 11) | (413 << 2) | (1 << 1) | 1, BASE)
        self.assertEqual(ins.mnemonic, "sradi.")

    def test_update_forms_move_base_and_trap_clean(self):
        memory = bytearray(128)
        struct.pack_into(">Q", memory, 32, 0x1122334455667788)
        gpr = [0] * 16
        gpr[1], gpr[3] = 64, 0xAABBCCDDEEFF0011
        words = [ds(62, 3, 1, -32, 1),   # stdu r3, -32(r1): r1 = 32
                 ds(58, 5, 1, 0, 1),     # ldu r5, 0(r1): r1 stays 32
                 BLR]
        got, tail = self.run_words(words, gpr, bytes(memory))
        self.assertEqual(int(got["gpr1"]), 32)
        self.assertEqual(int(got["gpr5"]), 0xAABBCCDDEEFF0011)
        self.assertIn("trapped=0", tail)
        # Out-of-arena update traps and writes neither base nor memory.
        gpr[1] = 4096
        got, tail = self.run_words([ds(62, 3, 1, -32, 1), BLR], gpr,
                                   bytes(memory))
        self.assertEqual(int(got["gpr1"]), 4096)
        self.assertIn("trapped=1", tail)
        # ra = 0 is not a valid update base; it traps by name.
        gpr[1] = 64
        got, tail = self.run_words([ds(58, 5, 0, 0, 1), BLR], gpr,
                                   bytes(memory))
        self.assertIn("trapped=1", tail)

    def test_rld_family_boundaries(self):
        cases = [
            # (word, a, b_or_dest, want)
            (md(3, 5, 0, 0, 0), 0x8000000000000001, 0,
             0x8000000000000001),
            (md(3, 5, 40, 24, 0), 0x0123456789ABCDEF, 0,
             rotl(0x0123456789ABCDEF, 40) & mask64(24, 63)),
            (md(3, 5, 1, 62, 1), 0x8000000000000001, 0,
             rotl(0x8000000000000001, 1) & mask64(0, 62)),
            # Scaling a small index by 4: rotate left 2 under mask
            # bits 0..61 keeps 12, not 0.
            (md(3, 5, 2, 61, 1), 3, 0, 12),
            # Alignment residue: rldicl mb=61 keeps src & 7.
            (md(3, 5, 0, 61, 0), 0x10000010, 0, 0),
            (md(3, 5, 63, 63, 2), 0x0123456789ABCDEF, 0,
             rotl(0x0123456789ABCDEF, 63) & mask64(63, 0)),
            (md(3, 5, 8, 8, 3), 0xFF, 0x0123456789ABCDEF,
             (0x0123456789ABCDEF & ~mask64(8, 63 - 8))
             | (rotl(0xFF, 8) & mask64(8, 63 - 8))),
            (mds(3, 5, 4, 0, 8), 0x8000000000000001, 65,
             rotl(0x8000000000000001, 1)),
            (mds(3, 5, 4, 62, 9), 0x0123456789ABCDEF, 64,
             rotl(0x0123456789ABCDEF, 0) & mask64(0, 62)),
        ]
        for word, a, b, want in cases:
            with self.subTest(word=hex(word)):
                gpr = [0] * 16
                gpr[3], gpr[4], gpr[5] = a, b, b
                got, tail = self.run_words([word, BLR], gpr)
                self.assertEqual(int(got["gpr5"]), want & MASK)
                self.assertIn("trapped=0", tail)
        # Record form sets CR0 from the 64-bit result.
        gpr = [0] * 16
        gpr[3] = MASK
        got, _ = self.run_words([md(3, 5, 0, 0, 0, rc=1), BLR], gpr)
        self.assertEqual(int(got["cr0"]), -1)

    def test_shift_arithmetic_immediates(self):
        gpr = [0] * 16
        gpr[3] = (-16) & MASK
        words = [x(824, 3, 5, 2), BLR]  # srawi r5, r3, 2 = -4
        got, _ = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), (-4) & MASK)
        gpr[3] = (-1) & MASK
        words = [(31 << 26) | (3 << 21) | (5 << 16) | (8 << 11) | (413 << 2) | (1 << 1), BLR]
        got, _ = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), MASK)

    def test_cr_logic(self):
        # cmpi cr0: r3 < 0 sets LT; cror copies LT to EQ bit of cr1,
        # then bc on cr1 EQ skips an addi.
        gpr = [0] * 16
        gpr[3] = MASK
        cror = (19 << 26) | (6 << 21) | (0 << 16) | (0 << 11) | (449 << 1)
        bc_eq_cr1 = (16 << 26) | (12 << 21) | (6 << 16) | (8 & 0xFFFC)
        words = [(11 << 26) | (0 << 21) | (3 << 16) | 0,  # cmpi cr0,r3,0
                 cror, bc_eq_cr1,
                 (14 << 26) | (5 << 21) | (0 << 16) | 7,  # addi r5,0,7
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), 0)
        self.assertIn("trapped=0", tail)

    def test_reservation_family(self):
        import struct as _s
        memory = bytearray(128)
        _s.pack_into(">I", memory, 16, 41)
        gpr = [0] * 16
        gpr[3], gpr[5] = 16, 42
        words = [x(20, 4, 3, 0),    # lwarx r4, 0, r3
                 x(150, 5, 3, 0),   # stwcx. r5, 0, r3
                 BLR]
        got, tail = self.run_words(words, gpr, bytes(memory))
        self.assertEqual(int(got["gpr4"]), 41)
        self.assertEqual(int(got["cr0"]), 0)  # EQ: stored
        self.assertIn("trapped=0", tail)
        # Without a reservation the conditional store writes nothing.
        got, _ = self.run_words([x(150, 5, 3, 0), BLR], gpr,
                                bytes(memory))
        self.assertNotEqual(int(got["cr0"]), 0)

    def test_mftb(self):
        # mftb r4, 268 (low) then r5, 269 (high): monotonic counter.
        def mftb(rt, tbr):
            spr = ((tbr & 31) << 16) | (((tbr >> 5) & 31) << 11)
            return (31 << 26) | (rt << 21) | spr | (371 << 1)
        self.assertEqual(decode(mftb(4, 268), BASE).mnemonic, "mftb")
        gpr = [0] * 16
        got, tail = self.run_words([mftb(4, 268), mftb(5, 268), BLR],
                                   gpr)
        self.assertLess(int(got["gpr4"]), int(got["gpr5"]))
        self.assertIn("trapped=0", tail)

    def test_fp_fused(self):
        # fmadd f3, f1, f2, f4 = f1*f4 + f2, exact product.
        word = (63 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (4 << 6) | (29 << 1)
        self.assertEqual(decode(word, BASE).mnemonic, "fmadd")
        words = [(50 << 26) | (1 << 21) | (3 << 16) | 0,    # lfd f1,0(r3)
                 (50 << 26) | (2 << 21) | (3 << 16) | 8,    # lfd f2,8(r3)
                 (50 << 26) | (4 << 21) | (3 << 16) | 16,   # lfd f4,16(r3)
                 word,
                 (54 << 26) | (3 << 21) | (3 << 16) | 24,   # stfd f3,24(r3)
                 BLR]
        import struct as _s
        memory = bytearray(64)
        _s.pack_into(">ddd", memory, 0, 1.5, 0.25, 2.0)
        gpr = [0] * 16
        got, tail = self.run_words(words, gpr, bytes(memory))
        self.assertIn("trapped=0", tail)
        self.assertEqual(_s.unpack_from(">d", bytes.fromhex(got["mem"]), 24)[0], 3.25)

    def test_neg(self):
        self.assertEqual(decode(x(104, 5, 3, 0), BASE).mnemonic, "neg")
        gpr = [0] * 16
        gpr[3] = 5
        got, _ = self.run_words([x(104, 5, 3, 0), BLR], gpr)
        self.assertEqual(int(got["gpr5"]), (-5) & MASK)

    def test_mfcr_mtcrf(self):
        self.assertEqual(decode(x(19, 5, 0, 0), BASE).mnemonic, "mfcr")
        gpr = [0] * 16
        gpr[3] = MASK
        words = [(11 << 26) | (3 << 16),          # cmpi cr0,r3,0 (LT)
                 x(19, 5, 0, 0),                  # mfcr r5
                 (31 << 26) | (5 << 21) | (0x80 << 12) | (144 << 1),
                 BLR]                             # mtcrf 0x80, r5
        got, tail = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]) >> 28, 8)  # LT in field 0
        self.assertEqual(int(got["cr0"]), -1)
        self.assertIn("trapped=0", tail)

    def test_mfocrf_mtocrf(self):
        # Bit 11 set with a one-bit FXM (bits 12..19) selects the
        # one-field forms; the field moves in place, other result
        # bits are zero in this model (undefined on hardware).
        def cr_word(xo, rt, fxm, one=True):
            return ((31 << 26) | (rt << 21) | (one << 20)
                    | (fxm << 12) | (xo << 1))
        self.assertEqual(decode(cr_word(19, 5, 0x80), BASE).mnemonic,
                         "mfocrf")
        self.assertEqual(decode(cr_word(144, 5, 0x80), BASE).mnemonic,
                         "mtocrf")
        self.assertEqual(
            decode(cr_word(144, 5, 0x81, one=False), BASE).mnemonic,
            "mtcrf")
        for bad in (cr_word(19, 5, 0x81), cr_word(19, 5, 0),
                    cr_word(144, 5, 0x81), cr_word(144, 5, 0)):
            with self.assertRaises(UnknownInstruction):
                decode(bad, BASE)
        gpr = [0] * 16
        gpr[3] = MASK
        words = [(11 << 26) | (3 << 16),          # cmpi cr0,r3,0 (LT)
                 cr_word(19, 5, 0x80),            # mfocrf r5, cr0
                 d(14, 6, 0, 0),
                 cr_word(144, 6, 0x80),           # mtocrf cr0, r6 = 0
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), 8 << 28)
        self.assertEqual(int(got["cr0"]), 2)  # no LT/GT/EQ bit set
        self.assertIn("trapped=0", tail)

    def test_vrsave_spr(self):
        # VRSAVE is SPR 256, a mask of vector registers in use
        # with no hardware effect; plain storage in the model.
        def spr_word(xo, rt, spr):
            return ((31 << 26) | (rt << 21) | ((spr & 31) << 16)
                    | ((spr >> 5) << 11) | (xo << 1))
        self.assertEqual(decode(spr_word(339, 5, 256), BASE).mnemonic,
                         "mfvrsave")
        self.assertEqual(decode(spr_word(467, 5, 256), BASE).mnemonic,
                         "mtvrsave")
        gpr = [0] * 16
        gpr[3] = 0x00FF00FF
        words = [spr_word(467, 3, 256),   # mtvrsave r3
                 spr_word(339, 5, 256),   # mfvrsave r5
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), 0x00FF00FF)
        self.assertIn("trapped=0", tail)

    def test_mcrf(self):
        # mcrf copies one CR field to another.
        def mcrf(bf, bfa):
            return (19 << 26) | (bf << 23) | (bfa << 18)
        self.assertEqual(decode(mcrf(6, 1), BASE).mnemonic, "mcrf")
        self.assertEqual(decode(mcrf(6, 1), BASE).ops,
                         {"bf": 6, "bfa": 1})
        with self.assertRaises(UnknownInstruction):
            decode(mcrf(6, 1) | (1 << 11), BASE)  # bb reserved
        gpr = [0] * 16
        gpr[3] = MASK
        words = [(11 << 26) | (1 << 23) | (3 << 16),  # cmpi cr1,r3,0
                 mcrf(6, 1),                          # mcrf cr6, cr1
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertEqual(int(got["cr6"]), -1)
        self.assertIn("trapped=0", tail)

    def test_rlwnm_rlwimi(self):
        # rlwnm r5, r3, r4, 0, 31: rotate by r4 low five bits.
        word = (23 << 26) | (3 << 21) | (5 << 16) | (4 << 11) | (0 << 6) | (31 << 1)
        self.assertEqual(decode(word, BASE).mnemonic, "rlwnm")
        gpr = [0] * 16
        gpr[3], gpr[4] = 0x80000001, 1
        got, _ = self.run_words([word, BLR], gpr)
        self.assertEqual(int(got["gpr5"]), 3)
        # rlwimi r5, r3, 16, 8, 15 inserts rotated byte.
        word = (20 << 26) | (3 << 21) | (5 << 16) | (16 << 11) | (8 << 6) | (15 << 1)
        self.assertEqual(decode(word, BASE).mnemonic, "rlwimi")
        gpr[3], gpr[5] = 0xFF, 0x12345678
        got, _ = self.run_words([word, BLR], gpr)
        self.assertEqual(int(got["gpr5"]), 0x12FF5678)

    def test_cache_ops(self):
        self.assertEqual(decode(x(278, 0, 3, 4), BASE).mnemonic, "dcbt")
        self.assertEqual(decode(x(598, 0, 0, 0), BASE).mnemonic, "sync")
        gpr = [0] * 16
        gpr[3] = 0
        memory = bytes([0xFF] * 128)
        got, tail = self.run_words([x(1014, 0, 3, 0), BLR], gpr, memory)
        self.assertEqual(got["mem"], "00" * 128)
        self.assertIn("trapped=0", tail)

    def test_carry_family_chains(self):
        # addc sets CA; adde consumes it. 2^64-1 + 1 carries, then
        # 5 + 7 + CA = 13, and the second add leaves CA clear, proven
        # by a following addze giving its operand unchanged.
        gpr = [0] * 16
        gpr[3], gpr[4], gpr[6], gpr[7] = MASK, 1, 5, 7
        words = [x(10, 5, 3, 4),    # addc r5 = 0, CA = 1
                 x(138, 8, 6, 7),   # adde r8 = 13, CA = 0
                 x(202, 9, 6, 0),   # addze r9 = 5 + CA = 5
                 BLR]
        got, tail = self.run_words(words, gpr)
        self.assertEqual((int(got["gpr5"]), int(got["gpr8"]),
                          int(got["gpr9"])), (0, 13, 5))
        self.assertIn("trapped=0", tail)
        # subfc: CA is NOT borrow. 3 - 5 borrows (CA=0); subfe then
        # computes rb + ~ra + CA.
        gpr[3], gpr[4], gpr[6], gpr[7] = 3, 5, 10, 20
        words = [x(8, 5, 3, 4),     # subfc r5 = 5-3 = 2, CA = 1
                 x(136, 8, 6, 7),   # subfe r8 = 20 + ~10 + 1 = 10
                 x(200, 9, 6, 0),   # subfze r9 = ~10 + CA(1) = -10
                 BLR]
        got, _ = self.run_words(words, gpr)
        self.assertEqual(int(got["gpr5"]), 2)
        self.assertEqual(int(got["gpr8"]), 10)
        self.assertEqual(int(got["gpr9"]), (-10) & MASK)
        # addic/addic./subfic set CA; addic. also records CR0.
        gpr[3] = MASK
        words = [d(12, 5, 3, 1),    # addic r5 = 0, CA = 1
                 x(202, 9, 6, 0),   # addze r9 = 10 + 1
                 d(13, 10, 3, -1),  # addic. r10 = -2, CR0 = -1, CA = 1
                 d(8, 11, 3, 0),    # subfic r11 = 0 + ~MASK + 1 = 1
                 BLR]
        gpr[6] = 10
        got, _ = self.run_words(words, gpr)
        self.assertEqual((int(got["gpr5"]), int(got["gpr9"]),
                          int(got["gpr10"]), int(got["gpr11"]),
                          int(got["cr0"])),
                         (0, 11, MASK - 1, 1, -1))
        # addme/subfme: ra + CA - 1 and ~ra + CA.
        gpr[3] = 5
        words = [d(12, 5, 3, -5),   # addic r5 = 0, CA = 1
                 x(234, 8, 3, 0),   # addme r8 = 5 + 1 - 1 = 5
                 x(232, 9, 3, 0),   # subfme r9 = ~5 + CA(1) - 1 = -6
                 BLR]
        got, _ = self.run_words(words, gpr)
        self.assertEqual((int(got["gpr8"]), int(got["gpr9"])),
                         (5, (-6) & MASK))

    def test_indexed_load_store_family(self):
        # X-form indexed loads/stores and their update forms,
        # including the 64-bit and algebraic forms real code
        # stops on (stdx first).
        table = {21: "ldx", 53: "ldux", 149: "stdx", 181: "stdux",
                 341: "lwax", 373: "lwaux", 279: "lhzx",
                 311: "lhzux", 343: "lhax", 375: "lhaux",
                 407: "sthx", 439: "sthux", 55: "lwzux",
                 119: "lbzux", 183: "stwux", 247: "stbux"}
        for xo, name in table.items():
            self.assertEqual(decode(x(xo, 3, 4, 5), BASE).mnemonic,
                             name)
        memory = bytearray(128)
        struct.pack_into(">Q", memory, 32, 0x1122334455667788)
        struct.pack_into(">I", memory, 48, 0x80000001)
        struct.pack_into(">H", memory, 56, 0x8001)
        gpr = [0] * 16
        gpr[4], gpr[5] = 16, 16        # EA 32
        gpr[6] = 0xAABBCCDDEEFF0011
        words = [x(21, 3, 4, 5),       # ldx r3 = [32]
                 x(149, 6, 4, 5),      # stdx r6 -> [32]
                 d(14, 5, 0, 32),
                 x(341, 7, 4, 5),      # lwax r7 = sext([48])
                 d(14, 5, 0, 40),
                 x(343, 8, 4, 5),      # lhax r8 = sext([56])
                 x(279, 9, 4, 5),      # lhzx r9 = [56]
                 d(14, 5, 0, 48),
                 x(53, 10, 4, 5),      # ldux r10, r4 = 64
                 x(407, 6, 4, 5),      # sthx r6 -> [112] low half
                 BLR]
        got, tail = self.run_words(words, gpr, bytes(memory))
        self.assertIn("trapped=0", tail)
        self.assertEqual(int(got["gpr3"]), 0x1122334455667788)
        self.assertEqual(int(got["gpr7"]), (-2147483647) & MASK)
        self.assertEqual(int(got["gpr8"]), (-32767) & MASK)
        self.assertEqual(int(got["gpr9"]), 0x8001)
        self.assertEqual(int(got["gpr4"]), 64)
        mem = bytes.fromhex(got["mem"])
        self.assertEqual(struct.unpack_from(">Q", mem, 32)[0],
                         0xAABBCCDDEEFF0011)
        self.assertEqual(struct.unpack_from(">H", mem, 112)[0],
                         0x0011)
        # Update with ra = 0 traps by name, writes nothing.
        got, tail = self.run_words([x(53, 3, 0, 5), BLR], gpr,
                                   bytes(memory))
        self.assertIn("trapped=1", tail)


if __name__ == "__main__":
    unittest.main()
