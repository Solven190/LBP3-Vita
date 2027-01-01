"""Synthetic SPU multi-segment dispatch tests.

Two executable segments, a direct call from the first into the
second and an indirect return back, lifted with a pc dispatcher,
compiled with -Werror and compared against the expected result.
Boundaries come from evidence only: the entry point, direct call
targets and resume sites. No game data.
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from spu_dispatch import (  # noqa: E402
    DiscoveryError, discover_spu, lift_spu_program,
    lift_image_dispatch)
from spu_image import SpuImage, SpuSegment  # noqa: E402


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def ri18(op, rt, imm):
    return (op << 25) | ((imm & 0x3FFFF) << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


IL = 0x081
BRASL = 0x062
BR = 0x064
AI = 0x1C
BI = 0x1A8

# Segment A at 0: il r3,40 ; brasl r1,0x100 ; ai r3,r3,1 ; bi r0
# The call links in r1 so r0 still holds the caller's exit address.
SEG_A = [ri16(IL, 3, 40), ri16(BRASL, 1, 0x100 // 4),
         ri10(AI, 3, 3, 1), rr(BI, 0, 0, 0)]
# Segment B at 0x100: ai r3,r3,1 ; bi r1
SEG_B = [ri10(AI, 3, 3, 1), rr(BI, 0, 1, 0)]
SEGMENTS = [(0, SEG_A), (0x100, SEG_B)]


def build_and_run(source, main):
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "lifted.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(source)
        with open(main_path, "w") as f:
            f.write(main)
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             "-I", os.path.join(ROOT, "engine"), gen, main_path,
             "-o", exe],
            check=True, capture_output=True, text=True)
        return subprocess.run([exe], check=True, capture_output=True,
                              text=True).stdout


def main_for(pc, link, exit_pc=0x200, steps=None):
    step_arg = f", {steps}" if steps is not None else ""
    return f"""
#include <cstdint>
#include <cstdio>
#include "spu/spu_dma.hpp"
#include "spu/spu_state.hpp"
namespace lbp3::spu {{
void spu_dispatch(SpuState&, LocalStore&, std::uint32_t,
                  std::uint64_t = 1000000, SpuMfc* = nullptr);
}}
int main() {{
    lbp3::LocalStore store(512);
    lbp3::SpuState s;
    s.pc = {pc};
    s.reg[0][0] = {link};
    lbp3::spu::spu_dispatch(s, store, {exit_pc}{step_arg});
    for (int j = 0; j < 4; ++j)
        std::printf("r3_%d=%u\\n", j, s.reg[3][j]);
    std::printf("pc=%u\\n", s.pc);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("trap_address=%u\\n", s.trap_address);
    std::printf("trap_reason=%s\\n", s.trap_reason);
    return 0;
}}
"""


class SpuDispatchTests(unittest.TestCase):
    def test_cross_segment_call_and_return(self):
        program = discover_spu(SEGMENTS, 0)
        self.assertEqual(set(program.seeds), {0, 0x100})
        # Entry, call resume site and callee are dispatch chunks.
        self.assertTrue({0, 8, 0x100} <= set(program.chunks))
        source = lift_spu_program(SEGMENTS, 0)
        out = build_and_run(source, main_for(0, 0x200))
        expected = 40 + 1 + 1  # callee adds one, resume adds one
        for j in range(4):
            self.assertIn(f"r3_{j}={expected}", out)
        self.assertIn("pc=512", out)  # exit sentinel 0x200
        self.assertIn("trapped=0", out)

    def test_unknown_pc_named_trap(self):
        source = lift_spu_program(SEGMENTS, 0)
        # 0x40 lies in the gap between the segments: no chunk.
        out = build_and_run(source, main_for(0x40, 0x200))
        self.assertIn("trapped=1", out)
        self.assertIn("trap_address=64", out)
        self.assertIn("trap_reason=unknown_pc", out)

    def test_direct_target_outside_image_named(self):
        segments = [(0, [ri16(BRASL, 0, 0x800 // 4),
                         rr(BI, 0, 0, 0)])]
        with self.assertRaises(DiscoveryError) as caught:
            discover_spu(segments, 0)
        self.assertIn("outside", str(caught.exception))
        self.assertIn("0x00000800", str(caught.exception))

    def test_entry_and_overlap_named(self):
        with self.assertRaises(DiscoveryError) as caught:
            discover_spu(SEGMENTS, 0x40)
        self.assertIn("entry", str(caught.exception))
        with self.assertRaises(DiscoveryError) as caught:
            discover_spu([(0, SEG_A), (8, SEG_B)], 0)
        self.assertIn("overlap", str(caught.exception))

    def test_unknown_reachable_named_unreachable_ignored(self):
        bad = [(0, [0x9FFFFFFF, rr(BI, 0, 0, 0)])]  # unused RRR
        with self.assertRaises(DiscoveryError) as caught:
            discover_spu(bad, 0)
        self.assertIn("unknown instruction", str(caught.exception))
        # The same word after an unconditional return is data, not
        # evidence: discovery does not decode it.
        ok = [(0, [rr(BI, 0, 0, 0), 0x9FFFFFFF])]
        program = discover_spu(ok, 0)
        self.assertEqual(set(program.chunks), {0})

    def test_step_limit_named_trap(self):
        # Two segments branching to each other: every hop passes
        # through the dispatcher, so the step limit counts it. A
        # loop inside one chunk never returns to the dispatcher
        # and is not counted, as with the PPU dispatcher.
        loop = [(0, [ri16(BR, 0, 0x100 // 4)]),
                (0x100, [ri16(BR, 0, -0x100 // 4)])]
        source = lift_spu_program(loop, 0)
        out = build_and_run(source, main_for(0, 0x200, steps=10))
        self.assertIn("trapped=1", out)
        self.assertIn("trap_reason=dispatch_step_limit", out)

    def test_image_dispatch_two_exec_segments(self):
        code_a = struct.pack(">4I", *SEG_A)
        code_b = struct.pack(">2I", *SEG_B)
        data = bytearray(0x200)
        data[0x80:0x80 + len(code_a)] = code_a
        data[0x100:0x100 + len(code_b)] = code_b
        image = SpuImage(
            offset=0, size=len(data), entry=0,
            segments=[SpuSegment(0x80, 0, len(code_a), len(code_a), 5),
                      SpuSegment(0x100, 0x100, len(code_b),
                                 len(code_b), 5),
                      SpuSegment(0x180, 0x180, 16, 16, 6)],
            sources=("segment 0",), data=bytes(data))
        source = lift_image_dispatch(image)
        out = build_and_run(source, main_for(0, 0x200))
        for j in range(4):
            self.assertIn(f"r3_{j}=42", out)
        self.assertIn("trapped=0", out)


if __name__ == "__main__":
    unittest.main()
