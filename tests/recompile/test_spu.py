"""Synthetic SPU decode/lift tests.

Generated C++ is compiled with -Werror and compared lane by lane
against an independent Python reference below on boundary values.
SPU single precision is not IEEE 754 (extended exponent range,
flush behaviour); the host float arithmetic used here is compared
as host float, and exact Cell behaviour is not claimed. Arithmetic
NaN results are compared as NaN, not by payload. No game data.
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from spu_decode import UnknownInstruction, decode  # noqa: E402
from spu_lift import lift_block  # noqa: E402

BASE = 0x1000


# Encoders, from the public SPU instruction formats.
def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri10(op, rt, ra, imm):
    return (op << 24) | ((imm & 0x3FF) << 14) | (ra << 7) | rt


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def ri18(op, rt, imm):
    return (op << 25) | ((imm & 0x3FFFF) << 7) | rt


def il(rt, imm):
    return ri16(0x081, rt, imm)


def ila(rt, imm):
    return ri18(0x21, rt, imm)


def ai(rt, ra, imm):
    return ri10(0x1C, rt, ra, imm)


def sfi(rt, ra, imm):
    return ri10(0x0C, rt, ra, imm)


def ori(rt, ra, imm):
    return ri10(0x04, rt, ra, imm)


def a(rt, ra, rb):
    return rr(0x0C0, rt, ra, rb)


def sf(rt, ra, rb):
    return rr(0x040, rt, ra, rb)


def or_(rt, ra, rb):
    return rr(0x041, rt, ra, rb)


def fa(rt, ra, rb):
    return rr(0x2C4, rt, ra, rb)


def fs(rt, ra, rb):
    return rr(0x2C5, rt, ra, rb)


def fm(rt, ra, rb):
    return rr(0x2C6, rt, ra, rb)


def lqd(rt, disp, ra):
    return ri10(0x34, rt, ra, disp // 16)


def stqd(rt, disp, ra):
    return ri10(0x24, rt, ra, disp // 16)


def br(target_index, index):
    return ri16(0x064, 0, target_index - index)


def brsl(rt, target_index, index):
    return ri16(0x066, rt, target_index - index)


def bi(ra):
    return rr(0x1A8, 0, ra, 0)


def bisl(rt, ra):
    return rr(0x1A9, rt, ra, 0)


LNOP = 0x00200000


def bits(value):
    return struct.unpack(">I", struct.pack(">f", value))[0]


def from_bits(value):
    return struct.unpack(">f", struct.pack(">I", value))[0]


def f32(value):
    try:
        return struct.unpack(">f", struct.pack(">f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def canon(value):
    return 0x7FC00000 if math.isnan(from_bits(value)) else value


def reference(words, reg_bits, memory):
    """Execute the SPU subset; returns (reg_bits, mem, pc)."""
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    mem = bytearray(memory)
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        nxt = pc + 4
        if m == "lnop":
            pass
        elif m == "il":
            reg[o["rt"]] = [o["imm"] & 0xFFFFFFFF] * 4
        elif m == "ila":
            reg[o["rt"]] = [o["imm"]] * 4
        elif m == "ai":
            reg[o["rt"]] = [(v + o["imm"]) & 0xFFFFFFFF
                            for v in reg[o["ra"]]]
        elif m == "sfi":
            reg[o["rt"]] = [(o["imm"] - v) & 0xFFFFFFFF
                            for v in reg[o["ra"]]]
        elif m == "ori":
            reg[o["rt"]] = [v | (o["imm"] & 0xFFFFFFFF)
                            for v in reg[o["ra"]]]
        elif m == "a":
            reg[o["rt"]] = [(x + y) & 0xFFFFFFFF for x, y in
                            zip(reg[o["ra"]], reg[o["rb"]])]
        elif m == "sf":
            reg[o["rt"]] = [(y - x) & 0xFFFFFFFF for x, y in
                            zip(reg[o["ra"]], reg[o["rb"]])]
        elif m == "or":
            reg[o["rt"]] = [x | y for x, y in
                            zip(reg[o["ra"]], reg[o["rb"]])]
        elif m in ("fa", "fs", "fm"):
            out = []
            for x, y in zip(reg[o["ra"]], reg[o["rb"]]):
                fx, fy = from_bits(x), from_bits(y)
                out.append(bits(f32({"fa": fx + fy, "fs": fx - fy,
                                     "fm": fx * fy}[m])))
            reg[o["rt"]] = out
        elif m in ("lqd", "stqd"):
            ea = ((reg[o["ra"]][0] + o["disp"]) & ~15) & 0xFFFFFFFF
            if m == "lqd":
                reg[o["rt"]] = [struct.unpack(
                    ">I", mem[ea + 4 * j:ea + 4 * j + 4])[0]
                    for j in range(4)]
            else:
                for j in range(4):
                    mem[ea + 4 * j:ea + 4 * j + 4] = struct.pack(
                        ">I", reg[o["rt"]][j])
        elif m == "br":
            nxt = o["target"]
        elif m == "brsl":
            reg[o["rt"]] = [pc + 4, 0, 0, 0]
            nxt = o["target"]
        elif m == "bi":
            nxt = reg[o["ra"]][0] & ~3
        elif m == "bisl":
            nxt = reg[o["ra"]][0] & ~3
            reg[o["rt"]] = [pc + 4, 0, 0, 0]
        else:
            raise AssertionError(f"reference lacks {m}")
        pc = nxt
    return reg, bytes(mem), pc


def run_generated(words, reg_bits, memory):
    source = lift_block(words, BASE, "lifted")
    init = "\n".join(
        f"    s.reg[{i}][{j}] = 0x{lane:08x}u;"
        for i, lanes in enumerate(reg_bits)
        for j, lane in enumerate(lanes) if lane)
    mem_init = ", ".join(str(b) for b in memory) or "0"
    main = f"""
#include <cstdint>
#include <cstdio>
#include "spu/spu_dma.hpp"
#include "spu/spu_state.hpp"
namespace lbp3::spu {{
void lifted(SpuState&, LocalStore&, SpuMfc* = nullptr);
}}
int main() {{
    lbp3::LocalStore store({len(memory)});
    unsigned char bytes[] = {{{mem_init}}};
    for (std::size_t i = 0; i < {len(memory)}; ++i)
        store.data(0)[i] = bytes[i];
    lbp3::SpuState s;
{init}
    lbp3::spu::lifted(s, store);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 4; ++j)
            std::printf("r%d_%d=%08x\\n", i, j, s.reg[i][j]);
    std::printf("pc=%llx\\n", (unsigned long long)s.pc);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("trap_address=%llx\\n",
        (unsigned long long)s.trap_address);
    std::printf("trap_word=%08x\\n", s.trap_word);
    std::printf("mem=");
    for (std::size_t i = 0; i < {len(memory)}; ++i)
        std::printf("%02x", store.data(0)[i]);
    std::printf("\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "lifted.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(source)
        with open(main_path, "w") as f:
            f.write(main)
        engine = os.path.join(ROOT, "engine")
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             "-I", engine, gen, main_path, "-o", exe],
            check=True, capture_output=True, text=True)
        out = subprocess.run([exe], check=True, capture_output=True,
                             text=True).stdout
    result = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        result[key] = value
    return result, out


class SpuTests(unittest.TestCase):
    def compare(self, words, reg_values, memory=bytes(256)):
        reg_bits = [[bits(v) if isinstance(v, float) else v
                     for v in lanes] for lanes in reg_values]
        want_reg, want_mem, want_pc = reference(words, reg_bits, memory)
        got, out = run_generated(words, reg_bits, memory)
        for i in range(16):
            for j in range(4):
                self.assertEqual(
                    canon(int(got[f"r{i}_{j}"], 16)),
                    canon(want_reg[i][j]), f"r{i} lane {j}")
        self.assertIn("trapped=0", out)
        self.assertEqual(int(got["pc"], 16), want_pc)
        self.assertEqual(got["mem"], want_mem.hex())
        return got

    def test_decode_forms_and_unsupported_named(self):
        self.assertEqual(decode(il(1, -5), BASE).mnemonic, "il")
        self.assertEqual(decode(il(1, -5), BASE).ops["imm"], -5)
        self.assertEqual(decode(ila(1, 0x3FFFF), BASE).ops["imm"],
                         0x3FFFF)
        self.assertEqual(decode(ai(1, 2, -512), BASE).ops["imm"], -512)
        self.assertEqual(decode(a(1, 2, 3), BASE).mnemonic, "a")
        self.assertEqual(decode(sf(1, 2, 3), BASE).mnemonic, "sf")
        self.assertEqual(decode(fa(1, 2, 3), BASE).mnemonic, "fa")
        self.assertEqual(decode(lqd(1, 32, 2), BASE).ops["disp"], 32)
        self.assertEqual(decode(lqd(1, -32, 2), BASE).ops["disp"], -32)
        self.assertEqual(decode(br(5, 2), BASE + 8).ops["target"],
                         BASE + 20)
        self.assertEqual(decode(bi(0), BASE).mnemonic, "bi")
        self.assertEqual(decode(LNOP, BASE).mnemonic, "lnop")
        # Halfword-shift and double-precision forms are not
        # decoded yet: unknown, named by address and word.
        for word in (rr(0x1F0, 1, 2, 3),      # orx, not yet
                     rr(0x1B3, 1, 2, 3),      # unused, below fsm
                     0x9FFFFFFF,  # unused RRR encoding
                     rr(0x0D0, 1, 2, 3)):     # byte add, none such
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_immediate_and_integer_boundaries(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [0xFFFFFFFF, 0x7FFFFFFF, 0, 5]
        reg[2] = [1, 1, 0x80000000, 7]
        words = [
            il(3, -1),            # all lanes 0xFFFFFFFF
            il(4, -32768),
            ila(5, 0x3FFFF),      # widest 18-bit immediate
            ai(6, 1, 1),          # wraps lane 0 to zero
            ai(7, 1, -512),       # most negative s10
            a(8, 1, 2),
            sf(9, 1, 2),          # rb - ra per lane
            sfi(10, 2, 0),        # negate
            ori(11, 2, -1),       # sign-extended immediate
            or_(12, 1, 1),        # register move
            LNOP,
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r3_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["r5_3"], 16), 0x3FFFF)
        self.assertEqual(int(got["r6_0"], 16), 0)
        self.assertEqual(int(got["r9_3"], 16), 2)
        self.assertEqual(int(got["r10_3"], 16), (-7) & 0xFFFFFFFF)

    def test_float_boundaries(self):
        reg = [[0.0] * 4 for _ in range(16)]
        reg[1] = [1.5, -0.0, math.inf, math.nan]
        reg[2] = [-2.25, -0.0, -math.inf, 2.0]
        reg[3] = [3.0e38, 1.0, -1.0, 0.1]
        words = [
            fa(4, 1, 2),      # -0.75, -0, NaN, NaN
            fs(5, 1, 2),      # 3.75, +0, +inf, NaN
            fm(6, 1, 2),      # -3.375, +0, -inf, NaN
            fa(7, 3, 3),      # host float overflow to +inf
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r4_0"], 16), bits(-0.75))
        self.assertEqual(int(got["r4_1"], 16), 0x80000000)
        self.assertEqual(int(got["r5_1"], 16), 0)
        self.assertTrue(math.isnan(from_bits(int(got["r4_2"], 16))))

    def test_local_store_load_store_alignment_and_order(self):
        memory = bytearray(256)
        lanes = [0x11223344, 0x80000000, 0x7FC12345, 5]
        for j, value in enumerate(lanes):
            memory[32 + 4 * j:36 + 4 * j] = struct.pack(">I", value)
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [18, 0, 0, 0]     # base; EA 18+16=34 aligns to 32
        reg[2] = [64, 0, 0, 0]
        words = [
            lqd(3, 16, 1),
            stqd(3, 2, 2),         # disp 2 encodes 0; EA 64
            lqd(4, -16, 2),        # EA 48, still zero
            bi(0),
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg, bytes(memory))
        for j, value in enumerate(lanes):
            self.assertEqual(int(got[f"r3_{j}"], 16), value)

    def test_branch_call_and_return(self):
        reg = [[0] * 4 for _ in range(16)]
        words = [
            brsl(0, 4, 0),     # call index 4, link in r0
            il(5, 42),         # return lands here
            br(6, 2),          # skip index 3..5 tail
            il(5, 99),         # skipped
            ai(6, 6, 7),       # callee: r6 += 7
            bi(0),             # return to link
            ila(7, BASE + 4 * 10),
            bisl(14, 7),       # indirect call to index 10
            il(8, 1),          # return lands here
            br(12, 9),         # skip the callee body
            ai(9, 9, 3),       # callee: r9 += 3
            bi(14),
            il(10, 7),
            ila(15, BASE + 4 * 15),
            bi(15),            # exit; r0 still holds the first link
        ]
        reg[0] = [BASE + 4 * len(words), 0, 0, 0]
        got = self.compare(words, reg)
        self.assertEqual(int(got["r5_0"], 16), 42)
        self.assertEqual(int(got["r6_0"], 16), 7)
        self.assertEqual(int(got["r9_0"], 16), 3)
        self.assertEqual(int(got["r10_0"], 16), 7)

    def test_load_out_of_local_store_traps_without_partial(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [256, 0, 0, 0]
        reg[3] = [9, 9, 9, 9]
        words = [lqd(3, 0, 1), bi(0)]
        got, out = run_generated(words, reg, bytes(264))
        self.assertIn("trapped=1", out)
        self.assertEqual(int(got["trap_address"], 16), BASE)
        self.assertEqual(int(got["trap_word"], 16), words[0])
        for j in range(4):
            self.assertEqual(int(got[f"r3_{j}"], 16), 9)

    def test_store_out_of_local_store_traps_without_partial(self):
        reg = [[0] * 4 for _ in range(16)]
        reg[1] = [256, 0, 0, 0]
        reg[3] = [9, 9, 9, 9]
        words = [stqd(3, 0, 1), bi(0)]
        got, out = run_generated(words, reg, bytes(264))
        self.assertIn("trapped=1", out)
        self.assertEqual(got["mem"], bytes(264).hex())

    def test_unknown_instruction_traps_named(self):
        reg = [[0] * 4 for _ in range(16)]
        words = [il(3, 1), rr(0x1F0, 1, 2, 3), bi(0)]  # orx unknown
        got, out = run_generated(words, reg, bytes(64))
        self.assertIn("trapped=1", out)
        self.assertEqual(int(got["trap_address"], 16), BASE + 4)
        self.assertEqual(int(got["trap_word"], 16), words[1])
        self.assertEqual(int(got["r3_0"], 16), 1)


if __name__ == "__main__":
    unittest.main()
