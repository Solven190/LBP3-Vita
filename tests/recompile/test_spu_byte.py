"""Synthetic SPU byte and unsigned-compare tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary values.
Byte compares work on the four independent bytes of each lane;
the logical (unsigned) compares treat word, halfword and byte
elements as unsigned, where the signed forms already present do
not. Byte immediate forms compare against the low eight bits of
the signed 10-bit immediate. There is no byte add/subtract in
the SPU instruction set. Encodings and semantics are from the
public SPU instruction formats and assembly specification.
No game data.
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
BMASK = 0xFF


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def clgt(rt, ra, rb):
    return rr(0x2C0, rt, ra, rb)


def clgth(rt, ra, rb):
    return rr(0x2C8, rt, ra, rb)


def ceqb(rt, ra, rb):
    return rr(0x3D0, rt, ra, rb)


def cgtb(rt, ra, rb):
    return rr(0x250, rt, ra, rb)


def clgtb(rt, ra, rb):
    return rr(0x2D0, rt, ra, rb)


def clgti(rt, ra, imm):
    return ri10(0x2C, rt, ra, imm)


def clgthi(rt, ra, imm):
    return ri10(0x2D, rt, ra, imm)


def ceqbi(rt, ra, imm):
    return ri10(0x7E, rt, ra, imm)


def cgtbi(rt, ra, imm):
    return ri10(0x4E, rt, ra, imm)


def clgtbi(rt, ra, imm):
    return ri10(0x2E, rt, ra, imm)


def bytes_of(lane):
    return [(lane >> shift) & BMASK for shift in (24, 16, 8, 0)]


def join_bytes(values):
    out = 0
    for value in values:
        out = (out << 8) | (value & BMASK)
    return out


def halves(lane):
    return (lane >> 16) & HMASK, lane & HMASK


def join_halves(hi, lo):
    return ((hi & HMASK) << 16) | (lo & HMASK)


def signed(value, bits):
    return value - (1 << bits) if value >> (bits - 1) else value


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
        if m == "clgt":
            out = [MASK if x > y else 0 for x, y in zip(a, b)]
        elif m == "clgti":
            out = [MASK if x > (imm & MASK) else 0 for x in a]
        elif m == "clgth":
            out = [join_halves(
                HMASK if halves(x)[0] > halves(y)[0] else 0,
                HMASK if halves(x)[1] > halves(y)[1] else 0)
                for x, y in zip(a, b)]
        elif m == "clgthi":
            out = [join_halves(
                HMASK if halves(x)[0] > (imm & HMASK) else 0,
                HMASK if halves(x)[1] > (imm & HMASK) else 0)
                for x in a]
        elif m in ("ceqb", "cgtb", "clgtb"):
            def cond(x, y):
                if m == "ceqb":
                    return x == y
                if m == "cgtb":
                    return signed(x, 8) > signed(y, 8)
                return x > y
            out = [join_bytes([BMASK if cond(x, y) else 0
                               for x, y in zip(bytes_of(p),
                                               bytes_of(q))])
                   for p, q in zip(a, b)]
        elif m in ("ceqbi", "cgtbi", "clgtbi"):
            def cond_imm(x):
                if m == "ceqbi":
                    return x == (imm & BMASK)
                if m == "cgtbi":
                    return signed(x, 8) > signed(imm & BMASK, 8)
                return x > (imm & BMASK)
            out = [join_bytes([BMASK if cond_imm(x) else 0
                               for x in bytes_of(p)]) for p in a]
        elif m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        else:
            raise AssertionError(f"reference lacks {m}")
        reg[o["rt"]] = out
        pc = nxt
    return reg, pc


class SpuByteTests(unittest.TestCase):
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
            (clgt(1, 2, 3), "clgt"), (clgth(1, 2, 3), "clgth"),
            (ceqb(1, 2, 3), "ceqb"), (cgtb(1, 2, 3), "cgtb"),
            (clgtb(1, 2, 3), "clgtb"),
            (clgti(1, 2, -1), "clgti"),
            (clgthi(1, 2, 511), "clgthi"),
            (ceqbi(1, 2, -1), "ceqbi"),
            (cgtbi(1, 2, -128), "cgtbi"),
            (clgtbi(1, 2, 255), "clgtbi"),
        ]
        for word, mnemonic in cases:
            self.assertEqual(decode(word, BASE).mnemonic, mnemonic)
        self.assertEqual(decode(clgtbi(1, 2, -512), BASE).ops["imm"],
                         -512)
        # Adjacent forms stay unknown, named by address and word:
        # the would-be byte add (no such instruction), andhi
        # (RI10) and an unused RR encoding below clz.
        for word in (rr(0x0D0, 1, 2, 3), ri10(0x15, 1, 2, 0),
                     rr(0x2A4, 1, 2, 3)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_unsigned_word_and_halfword_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Words/halves straddling the sign bit, where unsigned
        # and signed compares disagree.
        reg[1] = [0x80000000, 0xFFFFFFFF, 0x00007FFF, 0x7FFF8000]
        reg[2] = [0x7FFFFFFF, 0x00000000, 0x00008000, 0x80007FFF]
        words = [
            clgt(3, 1, 2),
            clgti(4, 1, -1),    # nothing exceeds 0xFFFFFFFF
            clgti(5, 1, 0),
            clgth(6, 1, 2),
            clgthi(7, 1, -1),   # nothing exceeds 0xFFFF
            clgthi(8, 1, 511),
            clgthi(9, 1, -512),  # compares against 0xFE00
            clgt(1, 1, 2),      # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), MASK)
        self.assertEqual(int(got["r3_2"], 16), 0)
        self.assertEqual(int(got["r4_1"], 16), 0)
        self.assertEqual(int(got["r6_0"], 16), 0xFFFF0000)
        self.assertEqual(int(got["r6_3"], 16), 0x0000FFFF)
        self.assertEqual(int(got["r9_1"], 16), 0xFFFFFFFF)

    def test_byte_compare_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        # Bytes: 0x80/0x7F/0xFF/0x00 against 0x7F/0x80/0xFF/0x01,
        # where signed and unsigned byte compares disagree.
        reg[1] = [0x807FFF00, 0x01020304, 0xFE008001, 0x7F807FFF]
        reg[2] = [0x7F80FF01, 0x04030201, 0x00FE7F80, 0x807F0080]
        words = [
            ceqb(3, 1, 2),
            cgtb(4, 1, 2),      # signed per byte
            clgtb(5, 1, 2),     # unsigned per byte
            ceqbi(6, 1, -1),    # low eight bits: 0xFF
            cgtbi(7, 1, -1),    # signed byte above -1
            cgtbi(8, 1, 127),
            clgtbi(9, 1, -1),   # nothing exceeds 0xFF
            clgtbi(10, 1, 0),
            ceqbi(11, 1, 256),  # low eight bits: 0x00
            clgtb(1, 1, 2),     # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0x0000FF00)
        self.assertEqual(int(got["r4_0"], 16), 0x00FF0000)
        self.assertEqual(int(got["r5_0"], 16), 0xFF000000)
        self.assertEqual(int(got["r6_0"], 16), 0x0000FF00)
        self.assertEqual(int(got["r7_0"], 16), 0x00FF00FF)
        self.assertEqual(int(got["r9_1"], 16), 0)
        self.assertEqual(int(got["r11_0"], 16), 0x000000FF)


if __name__ == "__main__":
    unittest.main()
