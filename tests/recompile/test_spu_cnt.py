"""Synthetic SPU count and sign-extend tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
clz counts leading zeros per word (zero gives 32), cntb counts
ones per byte, xsbh sign-extends the low byte of each halfword
to 16 bits, xshw the low halfword of each word to 32 bits, and
xswd the low word of each doubleword to 64 bits (the sign fills
the whole left word). Encodings and semantics are from the
public SPU ISA specification. No game data.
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


def rr(op, rt, ra):
    # The rb field is unused (///) in these forms.
    return (op << 21) | (ra << 7) | rt


def clz(rt, ra):
    return rr(0x2A5, rt, ra)


def cntb(rt, ra):
    return rr(0x2B4, rt, ra)


def xsbh(rt, ra):
    return rr(0x2B6, rt, ra)


def xshw(rt, ra):
    return rr(0x2AE, rt, ra)


def xswd(rt, ra):
    return rr(0x2A6, rt, ra)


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
        src = reg[o["ra"]] if "ra" in o else None
        if m == "clz":
            out = [32 - x.bit_length() for x in src]
        elif m == "cntb":
            out = [sum(bin((x >> s) & 0xFF).count("1")
                       << s for s in (24, 16, 8, 0))
                   for x in src]
        elif m == "xsbh":
            def ext16(x):
                hi = x >> 16
                lo = x & 0xFFFF
                if hi & 0x80:
                    hi |= 0xFF00
                else:
                    hi &= 0x00FF
                if lo & 0x80:
                    lo |= 0xFF00
                else:
                    lo &= 0x00FF
                return (hi << 16) | lo
            out = [ext16(x) & MASK for x in src]
        elif m == "xshw":
            out = [(x & 0xFFFF) | (0xFFFF0000 if x & 0x8000 else 0)
                   for x in src]
        elif m == "xswd":
            out = [MASK if src[1] & 0x80000000 else 0, src[1],
                   MASK if src[3] & 0x80000000 else 0, src[3]]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuCntTests(unittest.TestCase):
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
            (clz(1, 2), "clz"), (cntb(1, 2), "cntb"),
            (xsbh(1, 2), "xsbh"), (xshw(1, 2), "xshw"),
            (xswd(1, 2), "xswd"),
        ]
        for word, mnemonic in cases:
            ins = decode(word, BASE)
            self.assertEqual(ins.mnemonic, mnemonic)
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2})
        # Adjacent forms stay unknown, named by address and word:
        # avgb (RR) and the unused encoding below clz.
        for word in (rr(0x0D3, 1, 2), rr(0x2A4, 1, 2)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_count_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0, 1, 0x80000000, 0x00F0FF0F]
        reg[2] = [0xFFFFFFFF, 0x7FFFFFFF, 0x00010000, 0x01020304]
        words = [
            clz(3, 1),      # 32, 31, 0, 8
            clz(4, 2),      # 0, 1, 15, 7
            cntb(5, 1),     # 0,1,1,0 per byte of lane 3 etc.
            cntb(6, 2),     # 8 per byte in lane 0
            clz(1, 1),      # aliased target/source
            cntb(2, 2),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 32)
        self.assertEqual(int(got["r3_1"], 16), 31)
        self.assertEqual(int(got["r3_2"], 16), 0)
        self.assertEqual(int(got["r3_3"], 16), 8)
        self.assertEqual(int(got["r4_2"], 16), 15)
        self.assertEqual(int(got["r5_3"], 16), 0x00040804)
        self.assertEqual(int(got["r6_0"], 16), 0x08080808)
        self.assertEqual(int(got["r6_3"], 16), 0x01010201)

    def test_sign_extend_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Low byte/halfword/word sign bits set and clear, with
        # junk in the bits that must be overwritten by the sign.
        reg[1] = [0xAB80CD7F, 0x008000FF, 0x7F008001, 0]
        reg[2] = [0x12348000, 0xFFFF7FFF, 0x0000FFFF, 0x80000001]
        reg[3] = [0xDEADBEEF, 0x80000000, 0x12345678, 0x7FFFFFFF]
        words = [
            xsbh(4, 1),
            xshw(5, 2),
            xswd(6, 3),     # left words become sign fill
            xsbh(1, 1),     # aliased target/source
            xswd(3, 3),
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), 0xFF80007F)
        self.assertEqual(int(got["r4_1"], 16), 0xFF80FFFF)
        self.assertEqual(int(got["r4_2"], 16), 0x00000001)
        self.assertEqual(int(got["r5_0"], 16), 0xFFFF8000)
        self.assertEqual(int(got["r5_1"], 16), 0x00007FFF)
        self.assertEqual(int(got["r5_2"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r6_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r6_1"], 16), 0x80000000)
        self.assertEqual(int(got["r6_2"], 16), 0)
        self.assertEqual(int(got["r6_3"], 16), 0x7FFFFFFF)


if __name__ == "__main__":
    unittest.main()
