"""Synthetic SPU generate-controls tests.

Generated C++ is compiled with -Werror and compared lane by lane
against the independent Python reference below on boundary
addresses. The d-forms add the signed I7 field to the preferred
slot of ra, the x-forms add the preferred slots of ra and rb;
the low four address bits, aligned down to the element size,
place the insertion controls over the base mask 0x10..0x1F:
a byte gets 0x03, a halfword 0x02 0x03, a word 0x00..0x03 and
a doubleword 0x00..0x07. Encodings and semantics are from the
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

# mnemonic -> (x-form opcode, d-form opcode, element size)
FORMS = {
    "cb": (0x1D4, 0x1F4, 1),
    "ch": (0x1D5, 0x1F5, 2),
    "cw": (0x1D6, 0x1F6, 4),
    "cd": (0x1D7, 0x1F7, 8),
}


def xform(name, rt, ra, rb):
    return (FORMS[name][0] << 21) | (rb << 14) | (ra << 7) | rt


def dform(name, rt, ra, imm):
    return (FORMS[name][1] << 21) | ((imm & 0x7F) << 14) | (ra << 7) | rt


def mask(address, size):
    # Base controls select rb bytes 0x10..0x1F in shufb; the
    # aligned insertion position selects ra bytes instead: the
    # rightmost byte/halfword/word of the preferred slot, or
    # the leftmost doubleword.
    pos = address & (16 - size)
    control = [0x10 + i for i in range(16)]
    first = 4 - size if size < 8 else 0
    for i in range(size):
        control[pos + i] = first + i
    return [int.from_bytes(bytes(control[i:i + 4]), "big")
            for i in range(0, 16, 4)]


def reference(words, reg_bits):
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        if m == "bi":
            pc = reg[o["ra"]][0] & ~3
            continue
        size = FORMS[m[:2]][2]
        address = reg[o["ra"]][0]
        address += reg[o["rb"]][0] if "rb" in o else o["imm"]
        reg[o["rt"]] = mask(address & 0xFFFFFFFF, size)
        pc += 4
    return reg, pc


class SpuGenerateControlsTests(unittest.TestCase):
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
        for name in FORMS:
            ins = decode(xform(name, 1, 2, 3), BASE)
            self.assertEqual(ins.mnemonic, name + "x")
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "rb": 3})
            ins = decode(dform(name, 1, 2, -64), BASE)
            self.assertEqual(ins.mnemonic, name + "d")
            self.assertEqual(ins.ops, {"rt": 1, "ra": 2, "imm": -64})
            ins = decode(dform(name, 1, 2, 63), BASE)
            self.assertEqual(ins.ops["imm"], 63)
        # A neighbouring form stays unknown, named by address
        # and word: orx.
        word = (0x1F0 << 21) | (3 << 14) | (2 << 7) | 1
        with self.assertRaises(UnknownInstruction) as ctx:
            decode(word, BASE + 8)
        self.assertEqual(ctx.exception.address, BASE + 8)
        self.assertEqual(ctx.exception.word, word)

    def test_xform_boundary_addresses(self):
        reg = [[0] * 4 for _ in range(16)]
        # Only the preferred slots count; junk in other lanes
        # and above the low address bits must not leak in.
        reg[1] = [0x12345670, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        reg[2] = [15, 0xFFFFFFFF, 0, 0]
        reg[3] = [1, 0, 0, 0]
        reg[4] = [0xFFFFFFF8, 0, 0, 0]
        words = [
            xform("cb", 5, 1, 2),    # 0x...7f: byte 15
            xform("cb", 6, 2, 3),    # 16 wraps to byte 0
            xform("ch", 7, 2, 3),    # 16 -> halfword 0
            xform("ch", 8, 1, 3),    # 0x...71 -> halfword 0
            xform("cw", 9, 2, 2),    # 30 -> word 12
            xform("cw", 10, 4, 3),   # 0xfffffff9 -> word 8
            xform("cd", 11, 2, 3),   # 16 -> doubleword 0
            xform("cd", 12, 4, 2),   # 0x...f7 -> doubleword 0
            xform("cd", 13, 4, 4),   # 0x...f0 -> doubleword 0
            xform("cb", 2, 2, 3),    # aliased target/source
            xform("ch", 3, 1, 3),    # aliased target/rb
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        # Byte 15 is the only 0x03; the rest is the base mask.
        self.assertEqual(int(got["r5_0"], 16), 0x10111213)
        self.assertEqual(int(got["r5_3"], 16), 0x1C1D1E03)
        self.assertEqual(int(got["r6_0"], 16), 0x03111213)
        self.assertEqual(int(got["r7_0"], 16), 0x02031213)
        self.assertEqual(int(got["r9_3"], 16), 0x00010203)
        self.assertEqual(int(got["r10_2"], 16), 0x00010203)
        self.assertEqual(int(got["r11_0"], 16), 0x00010203)
        self.assertEqual(int(got["r11_1"], 16), 0x04050607)
        self.assertEqual(int(got["r11_2"], 16), 0x18191A1B)

    def test_dform_boundary_addresses(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [14, 0xFFFFFFFF, 0, 0]
        reg[2] = [0, 0, 0, 0]
        reg[3] = [0xFFFFFFF0, 0, 0, 0]
        words = [
            dform("cb", 4, 1, 1),     # 15
            dform("cb", 5, 2, -1),    # -1 -> byte 15
            dform("cb", 6, 2, -64),   # -64 -> byte 0
            dform("ch", 7, 1, 63),    # 77 -> halfword 12
            dform("ch", 8, 2, -1),    # -1 -> halfword 14
            dform("cw", 9, 3, 7),     # 0x...f7 -> word 4
            dform("cw", 10, 2, -4),   # -4 -> word 12
            dform("cd", 11, 2, 8),    # doubleword 8
            dform("cd", 12, 2, -8),   # -8 -> doubleword 8
            dform("cd", 13, 2, 7),    # 7 -> doubleword 0
            dform("cb", 1, 1, 0),     # aliased target/source
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_3"], 16), 0x1C1D1E03)
        self.assertEqual(int(got["r6_0"], 16), 0x03111213)
        self.assertEqual(int(got["r7_3"], 16), 0x02031E1F)
        self.assertEqual(int(got["r8_3"], 16), 0x1C1D0203)
        self.assertEqual(int(got["r9_1"], 16), 0x00010203)
        self.assertEqual(int(got["r11_2"], 16), 0x00010203)
        self.assertEqual(int(got["r11_3"], 16), 0x04050607)
        self.assertEqual(int(got["r13_0"], 16), 0x00010203)


if __name__ == "__main__":
    unittest.main()
