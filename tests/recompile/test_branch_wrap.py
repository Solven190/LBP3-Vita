"""Synthetic branch-target wrap tests for the PPU/SPU lifters.

A relative branch from near the image base can land below it, and
an absolute branch can encode a negative target; the decoder
reports that target as a negative Python int. The generated C++
must still name the wrapped 32-bit guest address, never a literal
like 0x-1000, which does not compile. The same masking applies to
the other pc/link values the lifters format (return address and
end-of-block pc at the top of the 32-bit space). No game data.
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from ppu_lift import lift_block as lift_ppu  # noqa: E402
from spu_lift import lift_block as lift_spu  # noqa: E402


# Encoders, from the public PowerPC and SPU instruction formats.
def ppu_b(offset, aa=0, lk=0):
    return (18 << 26) | (offset & 0x03FFFFFC) | (aa << 1) | lk


def ppu_bc(bo, bi, offset, aa=0, lk=0):
    return ((16 << 26) | (bo << 21) | (bi << 16)
            | (offset & 0xFFFC) | (aa << 1) | lk)


def spu_ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


class BranchWrapTests(unittest.TestCase):
    def test_ppu_relative_branch_below_base(self):
        # b/bl/bc at 0x1000 branching back 0x2000 lands at
        # -0x1000, i.e. the wrapped guest address 0xfffff000.
        for word in (ppu_b(-0x2000), ppu_b(-0x2000, lk=1),
                     ppu_bc(20, 0, -0x2000), ppu_bc(20, 0, -0x2000, lk=1)):
            source = lift_ppu([word], 0x1000, "lifted")
            self.assertNotIn("0x-", source)
            self.assertIn("s.pc = 0xfffff000; return;", source)
        # The link form still records the fallthrough address.
        source = lift_ppu([ppu_b(-0x2000, lk=1)], 0x1000, "lifted")
        self.assertIn("s.lr = 0x1004;", source)

    def test_ppu_absolute_branch_negative_target(self):
        # AA=1 makes the signed displacement the target itself.
        for word in (ppu_b(-0x1000, aa=1), ppu_bc(20, 0, -0x1000, aa=1)):
            source = lift_ppu([word], 0x10000, "lifted")
            self.assertNotIn("0x-", source)
            self.assertIn("s.pc = 0xfffff000; return;", source)

    def test_ppu_pc_and_lr_wrap_at_top(self):
        # bl at the last word of the 32-bit space: the target,
        # the return address, and the end-of-block pc all wrap.
        source = lift_ppu([ppu_b(8, lk=1)], 0xFFFFFFFC, "lifted")
        self.assertIn("s.lr = 0x0;", source)
        self.assertIn("s.pc = 0x4; return;", source)
        self.assertIn("s.pc = 0x0;", source)

    def test_spu_branch_below_base(self):
        # br/brz/brsl at 0x1000 branching back 0x2000 bytes
        # (imm counts words) land at the wrapped 0xfffff000.
        for word in (spu_ri16(0x064, 0, -0x800),    # br
                     spu_ri16(0x040, 1, -0x800),    # brz r1
                     spu_ri16(0x066, 2, -0x800)):   # brsl r2
            source = lift_spu([word], 0x1000, "lifted")
            self.assertNotIn("0x-", source)
            self.assertIn("s.pc = 0xfffff000u; return;", source)
        source = lift_spu([spu_ri16(0x066, 2, -0x800)], 0x1000, "lifted")
        self.assertIn("s.reg[2][0] = 0x1004u;", source)

    def test_spu_pc_and_link_wrap_at_top(self):
        source = lift_spu([spu_ri16(0x066, 2, 2)], 0xFFFFFFFC, "lifted")
        self.assertIn("s.reg[2][0] = 0x0u;", source)
        self.assertIn("s.pc = 0x4u; return;", source)
        self.assertIn("s.pc = 0x0u;", source)


if __name__ == "__main__":
    unittest.main()
