"""Synthetic PPU VMX (AltiVec) decode/lift tests.

Generated C++ is compiled with -Werror and compared lane by lane
against an independent Python reference below on boundary values:
quadword alignment, element order, signed zero, NaN and infinities.
Arithmetic NaN results are compared as NaN, not by payload, because
the payload a host produces is not modelled; load, store and move
preserve the exact bits and are compared exactly. No game data.
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from ppu_decode import UnknownInstruction, decode  # noqa: E402
from ppu_lift import lift_block  # noqa: E402
from test_ppu import BASE, BLR, d  # noqa: E402


# Encoders, from the public PowerPC/VMX formats.
def vx(vd, va, vb, xo):
    return (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo


def va_form(vd, va, vb, vc, xo):
    return ((4 << 26) | (vd << 21) | (va << 16) | (vb << 11)
            | (vc << 6) | xo)


def ls_x(vd, ra, rb, xo):
    # Vector load/store under opcode 31 uses the 10-bit XO field.
    return (31 << 26) | (vd << 21) | (ra << 16) | (rb << 11) | (xo << 1)


def lvx(vd, ra, rb):
    return ls_x(vd, ra, rb, 103)


def stvx(vd, ra, rb):
    return ls_x(vd, ra, rb, 231)


def vaddfp(vd, va, vb):
    return vx(vd, va, vb, 10)


def vsubfp(vd, va, vb):
    return vx(vd, va, vb, 74)


def vor(vd, va, vb):
    return vx(vd, va, vb, 1156)


def vmr(vd, va):
    return vor(vd, va, va)


def vmaddfp(vd, va, vb, vc):
    return va_form(vd, va, vb, vc, 46)


def vnmsubfp(vd, va, vb, vc):
    return va_form(vd, va, vb, vc, 47)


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
    """Arithmetic NaN payloads are host-defined; compare as NaN."""
    return 0x7FC00000 if math.isnan(from_bits(value)) else value


def fma(a, c, b):
    if math.isnan(a) or math.isnan(c) or math.isnan(b):
        return math.nan
    if math.isinf(a) or math.isinf(c):
        if a == 0 or c == 0:
            return math.nan
        product = math.copysign(math.inf, a) * math.copysign(1, c)
        if math.isinf(b) and (b > 0) != (product > 0):
            return math.nan
        return product
    if math.isinf(b):
        return b
    # Exact product and sum, rounded once to single precision.
    exact = Fraction(a) * Fraction(c) + Fraction(b)
    if exact == 0:
        # A zero sum of like-signed zeros keeps the sign; an exact
        # cancellation is +0 under round-to-nearest.
        if a == 0 or c == 0:
            product_zero = math.copysign(1, a) * math.copysign(1, c)
            if b == 0 and math.copysign(1, b) == product_zero:
                return math.copysign(0.0, product_zero)
        return 0.0
    return f32(float(exact))


def reference(words, vr_bits, memory):
    """Execute the VMX subset; returns (vr_bits, mem)."""
    vr = [list(lanes) for lanes in vr_bits]
    vr += [[0] * 4 for _ in range(32 - len(vr))]
    mem = bytearray(memory)
    gpr = [0] * 32

    def ea(o):
        # Quadword access: the low four address bits are ignored.
        return (((gpr[o["ra"]] if o["ra"] else 0) + gpr[o["rb"]])
                & ~15)

    for i, word in enumerate(words):
        ins = decode(word, BASE + 4 * i)
        m = ins.mnemonic
        o = ins.ops
        if m == "blr":
            break
        elif m == "addi":
            gpr[o["rt"]] = ((gpr[o["ra"]] if o["ra"] else 0)
                            + o["si"]) & ((1 << 64) - 1)
        elif m in ("lvx", "lvxl"):
            a = ea(o)
            vr[o["vrt"]] = [struct.unpack(">I", mem[a + 4 * j:
                                                   a + 4 * j + 4])[0]
                            for j in range(4)]
        elif m in ("stvx", "stvxl"):
            a = ea(o)
            for j in range(4):
                mem[a + 4 * j:a + 4 * j + 4] = struct.pack(
                    ">I", vr[o["vrt"]][j])
        elif m in ("vaddfp", "vsubfp"):
            for j in range(4):
                a = from_bits(vr[o["vra"]][j])
                b = from_bits(vr[o["vrb"]][j])
                vr[o["vrt"]][j] = bits(f32(a + b if m == "vaddfp"
                                           else a - b))
        elif m in ("vmaddfp", "vnmsubfp"):
            for j in range(4):
                a = from_bits(vr[o["vra"]][j])
                b = from_bits(vr[o["vrb"]][j])
                c = from_bits(vr[o["vrc"]][j])
                if m == "vmaddfp":
                    vr[o["vrt"]][j] = bits(fma(a, c, b))
                else:
                    vr[o["vrt"]][j] = bits(-fma(a, c, -b))
        elif m in ("vmaxfp", "vminfp"):
            for j in range(4):
                a = from_bits(vr[o["vra"]][j])
                b = from_bits(vr[o["vrb"]][j])
                take_a = a > b if m == "vmaxfp" else a < b
                vr[o["vrt"]][j] = vr[o["vra"]][j] if take_a \
                    else vr[o["vrb"]][j]
        elif m in ("vrefp", "vrsqrtefp", "vexptefp", "vlogefp",
                   "vrfin", "vrfiz", "vrfip", "vrfim"):
            # Estimates modelled exact, a documented divergence
            # inside the hardware estimate bound.
            for j in range(4):
                a = from_bits(vr[o["vrb"]][j])
                try:
                    if m == "vrefp":
                        r = math.copysign(math.inf, a) if a == 0 \
                            else 1.0 / a
                    elif m == "vrsqrtefp":
                        r = (math.copysign(math.inf, a) if a == 0
                             else 1.0 / math.sqrt(a) if a > 0
                             else math.nan)
                    elif m == "vexptefp":
                        r = 2.0 ** a
                    elif m == "vlogefp":
                        r = (math.nan if a < 0 else
                             -math.inf if a == 0 else math.log2(a))
                    elif m == "vrfin":
                        r = float(round(a)) if math.isfinite(a) else a
                    elif m == "vrfiz":
                        r = float(math.trunc(a)) if math.isfinite(a) \
                            else a
                    elif m == "vrfip":
                        r = float(math.ceil(a)) if math.isfinite(a) \
                            else a
                    else:
                        r = float(math.floor(a)) if math.isfinite(a) \
                            else a
                except OverflowError:
                    r = math.inf
                vr[o["vrt"]][j] = bits(f32(r))
        elif m == "vor":
            for j in range(4):
                vr[o["vrt"]][j] = vr[o["vra"]][j] | vr[o["vrb"]][j]
        else:
            raise AssertionError(f"reference lacks {m}")
    return vr, bytes(mem)


def run_generated(words, vr_bits, memory):
    source = lift_block(words, BASE, "lifted")
    init = "\n".join(
        f"    s.vr[{i}][{j}] = 0x{lane:08x}u;"
        for i, lanes in enumerate(vr_bits)
        for j, lane in enumerate(lanes) if lane)
    mem_init = ", ".join(str(b) for b in memory)
    main = f"""
#include <cstdint>
#include <cstdio>
#include "guest/ppu_state.hpp"
namespace lbp3::guest {{ void lifted(PpuState&, GuestMemory&); }}
int main() {{
    lbp3::GuestMemory memory({len(memory)});
    unsigned char bytes[] = {{{mem_init}}};
    for (std::size_t i = 0; i < sizeof(bytes); ++i) memory.data(0)[i] = bytes[i];
    lbp3::PpuState s;
{init}
    lbp3::guest::lifted(s, memory);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 4; ++j)
            std::printf("vr%d_%d=%08x\\n", i, j, s.vr[i][j]);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("trap_address=%llx\\n",
        (unsigned long long)s.trap_address);
    std::printf("trap_word=%08x\\n", s.trap_word);
    std::printf("mem=");
    for (std::size_t i = 0; i < {len(memory)}; ++i)
        std::printf("%02x", memory.data(0)[i]);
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
             "-I", engine, gen, main_path,
             os.path.join(engine, "guest", "guest_memory.cpp"),
             "-o", exe], check=True, capture_output=True, text=True)
        out = subprocess.run([exe], check=True, capture_output=True,
                             text=True).stdout
    result = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        result[key] = value
    return result, out


class VmxTests(unittest.TestCase):
    def compare(self, words, vr_values, memory=bytes(64)):
        vr_bits = [[bits(v) for v in lanes] for lanes in vr_values]
        want_vr, want_mem = reference(words, vr_bits, memory)
        got, out = run_generated(words, vr_bits, memory)
        for i in range(16):
            for j in range(4):
                self.assertEqual(
                    canon(int(got[f"vr{i}_{j}"], 16)),
                    canon(want_vr[i][j]), f"vr{i} lane {j}")
        self.assertIn("trapped=0", out)
        self.assertEqual(got["mem"], want_mem.hex())
        return got

    def test_decode_forms_and_unsupported_named(self):
        self.assertEqual(decode(lvx(1, 3, 4), BASE).mnemonic, "lvx")
        self.assertEqual(decode(ls_x(1, 3, 4, 359), BASE).mnemonic,
                         "lvxl")
        self.assertEqual(decode(stvx(1, 3, 4), BASE).mnemonic, "stvx")
        self.assertEqual(decode(ls_x(1, 3, 4, 487), BASE).mnemonic,
                         "stvxl")
        self.assertEqual(decode(vaddfp(1, 2, 3), BASE).mnemonic,
                         "vaddfp")
        self.assertEqual(decode(vsubfp(1, 2, 3), BASE).mnemonic,
                         "vsubfp")
        self.assertEqual(decode(vmaddfp(1, 2, 3, 4), BASE).mnemonic,
                         "vmaddfp")
        self.assertEqual(decode(vnmsubfp(1, 2, 3, 4), BASE).mnemonic,
                         "vnmsubfp")
        self.assertEqual(decode(vor(1, 2, 3), BASE).mnemonic, "vor")
        ins = decode(vmaddfp(5, 6, 7, 8), BASE)
        self.assertEqual((ins.ops["vrt"], ins.ops["vra"],
                          ins.ops["vrb"], ins.ops["vrc"]), (5, 6, 7, 8))
        # Bounds compare and VSCR moves are not
        # decoded yet: unknown, named by address and word, never
        # guessed. Integer families live in test_vmx_int.py.
        for word in (vx(1, 2, 3, 966),          # vcmpbfp
                     vx(1, 0, 0, 1540)):        # mfvscr
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_load_store_alignment_and_element_order(self):
        memory = bytearray(64)
        lanes = [1.5, -0.0, 3.25, -4.5]
        for j, value in enumerate(lanes):
            memory[16 + 4 * j:20 + 4 * j] = struct.pack(">f", value)
        for j, value in enumerate([5.5, 6.5, 7.5, 8.5]):
            memory[32 + 4 * j:36 + 4 * j] = struct.pack(">f", value)
        words = [
            d(14, 3, 0, 18),
            d(14, 4, 0, 0),
            lvx(1, 3, 4),        # EA 18 aligns down to 16
            d(14, 5, 0, 32),
            lvx(2, 0, 5),        # ra=0 means literal zero
            d(14, 6, 0, 50),
            stvx(1, 6, 4),       # EA 50 aligns down to 48
            BLR,
        ]
        got = self.compare(words, [[0.0] * 4] * 4, bytes(memory))
        for j, value in enumerate(lanes):
            self.assertEqual(int(got[f"vr1_{j}"], 16), bits(value))
        self.assertEqual(int(got["vr1_1"], 16), 0x80000000)  # -0 kept
        self.assertEqual(int(got["vr2_0"], 16), bits(5.5))
        self.assertEqual(int(got["vr2_3"], 16), bits(8.5))

    def test_add_subtract_boundaries(self):
        vr = [[0.0] * 4 for _ in range(16)]
        vr[1] = [1.5, -0.0, math.inf, math.nan]
        vr[2] = [-2.25, -0.0, -math.inf, 1.0]
        vr[3] = [3.0e38, 1.0, -1.0, 0.1]
        words = [
            vaddfp(4, 1, 2),     # -0.75, -0, NaN, NaN
            vsubfp(5, 1, 2),     # 3.75, +0, +inf, NaN
            vaddfp(6, 3, 3),     # single overflow to +inf
            vsubfp(7, 2, 1),     # -3.75, +0, -inf, NaN
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr4_0"], 16), bits(-0.75))
        self.assertEqual(int(got["vr4_1"], 16), 0x80000000)
        self.assertEqual(int(got["vr5_1"], 16), 0)
        self.assertTrue(math.isnan(from_bits(int(got["vr4_2"], 16))))
        self.assertEqual(int(got["vr6_0"], 16), bits(math.inf))

    def test_multiply_add_and_negative_multiply_subtract(self):
        # VMX has no plain float multiply; vmaddfp is the multiply,
        # fused with the add and rounded once.
        vr = [[0.0] * 4 for _ in range(16)]
        a = f32(4097 / 4096)
        vr[1] = [2.0, a, math.inf, -0.0]
        vr[2] = [1.0, -f32(1 + 2.0 ** -11), 1.0, -0.0]   # addend
        vr[3] = [3.0, a, 0.0, 2.0]                       # multiplier
        vr[4] = [2.0, 0.0, 0.0, 0.0]
        vr[5] = [6.0, 0.0, 0.0, 0.0]
        vr[6] = [3.0, 0.0, 0.0, 0.0]
        words = [
            vmaddfp(7, 1, 2, 3),    # 7, 2^-24 fused, NaN, -0
            vnmsubfp(8, 4, 5, 6),   # -(2*3-6) = -0
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr7_0"], 16), bits(7.0))
        self.assertEqual(int(got["vr7_1"], 16), bits(2.0 ** -24))
        self.assertTrue(math.isnan(from_bits(int(got["vr7_2"], 16))))
        self.assertEqual(int(got["vr7_3"], 16), 0x80000000)
        self.assertEqual(int(got["vr8_0"], 16), 0x80000000)

    def test_move_preserves_exact_bits(self):
        vr_bits = [[0] * 4 for _ in range(16)]
        vr_bits[1] = [0x7FC12345, 0x80000000, 0xFFC00001, 0x00000001]
        vr_bits[2] = [0x0000000F, 0x7F800000, 0x00000000, 0xFFFFFFFF]
        words = [vmr(3, 1), vor(4, 1, 2), BLR]
        want_vr, want_mem = reference(words, vr_bits, bytes(64))
        got, out = run_generated(words, vr_bits, bytes(64))
        self.assertIn("trapped=0", out)
        for i in (3, 4):
            for j in range(4):
                self.assertEqual(int(got[f"vr{i}_{j}"], 16),
                                 want_vr[i][j], f"vr{i} lane {j}")
        self.assertEqual(got["mem"], want_mem.hex())

    def test_load_out_of_arena_traps_without_partial_update(self):
        vr = [[0.0] * 4 for _ in range(16)]
        vr[1] = [9.0, 9.0, 9.0, 9.0]
        words = [d(14, 3, 0, 64), d(14, 4, 0, 0), lvx(1, 3, 4), BLR]
        vr_bits = [[bits(v) for v in lanes] for lanes in vr]
        got, out = run_generated(words, vr_bits, bytes(72))
        self.assertIn("trapped=1", out)
        self.assertEqual(int(got["trap_address"], 16), BASE + 8)
        self.assertEqual(int(got["trap_word"], 16), lvx(1, 3, 4))
        for j in range(4):
            self.assertEqual(int(got[f"vr1_{j}"], 16), bits(9.0))

    def test_store_out_of_arena_traps_without_partial_write(self):
        vr = [[0.0] * 4 for _ in range(16)]
        vr[1] = [9.0, 9.0, 9.0, 9.0]
        words = [d(14, 3, 0, 64), d(14, 4, 0, 0), stvx(1, 3, 4), BLR]
        vr_bits = [[bits(v) for v in lanes] for lanes in vr]
        got, out = run_generated(words, vr_bits, bytes(72))
        self.assertIn("trapped=1", out)
        self.assertEqual(got["mem"], bytes(72).hex())

    def test_max_min_float(self):
        self.assertEqual(decode(vx(3, 1, 2, 1034), BASE).mnemonic,
                         "vmaxfp")
        self.assertEqual(decode(vx(3, 1, 2, 1098), BASE).mnemonic,
                         "vminfp")
        vr = [[0.0] * 4 for _ in range(16)]
        vr[1] = [1.5, -2.0, math.nan, 3.0]
        vr[2] = [1.0, -3.0, 4.0, math.nan]
        words = [vx(3, 1, 2, 1034), vx(4, 1, 2, 1098), BLR]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr3_0"], 16), bits(1.5))
        self.assertEqual(int(got["vr3_2"], 16), bits(4.0))
        self.assertEqual(int(got["vr4_1"], 16), bits(-3.0))

    def test_estimate_and_round_unary(self):
        table = {266: "vrefp", 330: "vrsqrtefp", 394: "vexptefp",
                 458: "vlogefp", 522: "vrfin", 586: "vrfiz",
                 650: "vrfip", 714: "vrfim"}
        for xo, name in table.items():
            self.assertEqual(decode(vx(3, 0, 2, xo), BASE).mnemonic,
                             name)
        vr = [[0.0] * 4 for _ in range(16)]
        vr[1] = [4.0, 0.5, -1.5, 2.5]
        vr[2] = [0.0, math.inf, 1.0, -0.5]
        words = [vx(3, 0, 1, 266),   # vrefp
                 vx(4, 0, 1, 330),   # vrsqrtefp, NaN lane canon
                 vx(5, 0, 1, 394),   # vexptefp
                 vx(6, 0, 2, 458),   # vlogefp, -inf lane
                 vx(7, 0, 1, 522),   # vrfin ties to even
                 vx(8, 0, 1, 586),   # vrfiz
                 vx(9, 0, 1, 650),   # vrfip
                 vx(10, 0, 1, 714),  # vrfim
                 BLR]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr3_0"], 16), bits(0.25))
        self.assertEqual(int(got["vr7_3"], 16), bits(2.0))
        self.assertEqual(int(got["vr9_2"], 16), bits(-1.0))


if __name__ == "__main__":
    unittest.main()
