"""Synthetic PPU floating-point decode/lift tests.

Generated C++ is compiled with -Werror and compared bit by bit
against an independent Python reference below on boundary values:
signed zero, large and small magnitudes, NaN, infinities and
rounding. No game data. FPSCR exception bits and rounding-mode
control are not modelled; the record form traps by name.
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

from ppu_decode import UnknownInstruction, decode  # noqa: E402
from ppu_lift import lift_block  # noqa: E402
from test_ppu import BASE, BLR, d  # noqa: E402

MASK64 = (1 << 64) - 1


# Encoders, from the public PowerPC formats.
def fp_d(op, frt, ra, disp):
    return d(op, frt, ra, disp)


def fp_a(op, frt, fra, frb, frc, xo, rc=0):
    return ((op << 26) | (frt << 21) | (fra << 16) | (frb << 11)
            | (frc << 6) | (xo << 1) | rc)


def fp_x(xo, frt, fra, frb, rc=0):
    return ((63 << 26) | (frt << 21) | (fra << 16) | (frb << 11)
            | (xo << 1) | rc)


def fcmp(xo, bf, fra, frb):
    return (63 << 26) | (bf << 23) | (fra << 16) | (frb << 11) | (xo << 1)


def bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def from_bits(value):
    return struct.unpack(">d", struct.pack(">Q", value & MASK64))[0]


def f32(value):
    try:
        return struct.unpack(">f", struct.pack(">f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def reference(words, fpr_bits, memory):
    """Execute the floating-point subset; returns (fpr_bits, cr, mem)."""
    fpr = [from_bits(v) for v in fpr_bits] + [0.0] * (32 - len(fpr_bits))
    cr = [0] * 8
    mem = bytearray(memory)
    gpr = [0] * 32

    def ea(o):
        return ((gpr[o["ra"]] if o["ra"] else 0) + o["d"]) & MASK64

    for i, word in enumerate(words):
        ins = decode(word, BASE + 4 * i)
        m = ins.mnemonic.rstrip(".")
        o = ins.ops
        if m == "blr":
            break
        elif m == "addi":
            gpr[o["rt"]] = ((gpr[o["ra"]] if o["ra"] else 0)
                            + o["si"]) & MASK64
        elif m == "lfs":
            a = ea(o)
            fpr[o["frt"]] = struct.unpack(
                ">f", mem[a:a + 4])[0]
        elif m == "lfd":
            a = ea(o)
            fpr[o["frt"]] = struct.unpack(">d", mem[a:a + 8])[0]
        elif m == "stfs":
            a = ea(o)
            mem[a:a + 4] = struct.pack(">f", fpr[o["frt"]])
        elif m == "stfd":
            a = ea(o)
            mem[a:a + 8] = struct.pack(">d", fpr[o["frt"]])
        elif m in ("fadd", "fsub", "fdiv", "fmul",
                   "fadds", "fsubs", "fdivs", "fmuls"):
            single = m.endswith("s")
            a = f32(fpr[o["fra"]]) if single else fpr[o["fra"]]
            b = fpr[o["frc"]] if m.startswith("fmul") else fpr[o["frb"]]
            b = f32(b) if single else b
            base = m.rstrip("s")
            try:
                if base == "fadd":
                    r = a + b
                elif base == "fsub":
                    r = a - b
                elif base == "fmul":
                    r = a * b
                else:
                    r = a / b
            except ZeroDivisionError:
                if math.isnan(a) or a == 0:
                    r = math.nan
                else:
                    r = math.copysign(math.inf, a) * math.copysign(1, b)
            fpr[o["frt"]] = f32(r) if single else r
        elif m in ("fcmpu", "fcmpo"):
            a, b = fpr[o["fra"]], fpr[o["frb"]]
            if math.isnan(a) or math.isnan(b):
                cr[o["bf"]] = 2          # unordered
            else:
                cr[o["bf"]] = -1 if a < b else 1 if a > b else 0
        elif m == "frsp":
            fpr[o["frt"]] = f32(fpr[o["frb"]])
        elif m == "fmr":
            fpr[o["frt"]] = fpr[o["frb"]]
        elif m == "fneg":
            fpr[o["frt"]] = -fpr[o["frb"]]
        elif m == "fabs":
            fpr[o["frt"]] = abs(fpr[o["frb"]])
        elif m in ("fctiw", "fctiwz", "fctid", "fctidz"):
            wide = m in ("fctid", "fctidz")
            v = fpr[o["frb"]]
            if math.isnan(v):
                r = -(1 << 63) if wide else -(1 << 31)
            else:
                r = math.trunc(v) if m.endswith("z") else round(v)
                lo, hi = (-(1 << 63), (1 << 63) - 1) if wide else \
                    (-(1 << 31), (1 << 31) - 1)
                r = min(hi, max(lo, r))
            fpr[o["frt"]] = from_bits(r & MASK64)
        elif m == "fcfid":
            raw = bits(fpr[o["frb"]])
            signed = raw - (1 << 64) if raw >> 63 else raw
            fpr[o["frt"]] = float(signed)
        else:
            raise AssertionError(f"reference lacks {m}")
    return [bits(v) for v in fpr], cr, bytes(mem)


def run_generated(words, fpr_bits, memory):
    source = lift_block(words, BASE, "lifted")
    init = "\n".join(
        f"    s.fpr[{i}] = std::bit_cast<double>("
        f"std::uint64_t{{0x{v:016x}}});"
        for i, v in enumerate(fpr_bits) if v)
    mem_init = ", ".join(str(b) for b in memory)
    main = f"""
#include <bit>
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
    for (int i = 0; i < 16; ++i) std::printf("fpr%d=%016llx\\n", i,
        (unsigned long long)std::bit_cast<std::uint64_t>(s.fpr[i]));
    for (int i = 0; i < 8; ++i) std::printf("cr%d=%d\\n", i, s.cr[i]);
    std::printf("trapped=%d trap_reason=%s\\n", s.trapped ? 1 : 0,
        s.trap_reason);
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


class FloatTests(unittest.TestCase):
    def compare(self, words, fpr_values, memory=bytes(64)):
        fpr_bits = [bits(v) for v in fpr_values]
        want_fpr, want_cr, want_mem = reference(words, fpr_bits, memory)
        got, out = run_generated(words, fpr_bits, memory)
        for i in range(16):
            self.assertEqual(int(got[f"fpr{i}"], 16), want_fpr[i],
                             f"fpr{i}")
        for i in range(8):
            self.assertEqual(int(got[f"cr{i}"]), want_cr[i], f"cr{i}")
        self.assertIn("trapped=0", out)
        self.assertEqual(got["mem"], want_mem.hex())
        return got

    def test_decode_forms_and_unsupported_named(self):
        self.assertEqual(decode(fp_d(48, 1, 3, 8), BASE).mnemonic, "lfs")
        self.assertEqual(decode(fp_d(50, 1, 3, 8), BASE).mnemonic, "lfd")
        self.assertEqual(decode(fp_d(52, 1, 3, 8), BASE).mnemonic, "stfs")
        self.assertEqual(decode(fp_d(54, 1, 3, 8), BASE).mnemonic, "stfd")
        self.assertEqual(decode(fp_a(63, 1, 2, 3, 0, 21), BASE).mnemonic,
                         "fadd")
        self.assertEqual(decode(fp_a(59, 1, 2, 3, 0, 21), BASE).mnemonic,
                         "fadds")
        self.assertEqual(decode(fp_a(63, 1, 2, 0, 3, 25), BASE).mnemonic,
                         "fmul")
        self.assertEqual(decode(fcmp(0, 2, 1, 3), BASE).ops["bf"], 2)
        self.assertEqual(decode(fp_x(15, 1, 0, 2), BASE).mnemonic,
                         "fctiwz")
        # Update forms, fused multiply-add and FPSCR moves stay
        # unknown, named by address and word, never guessed.
        for word in (fp_d(49, 1, 3, 8), fp_d(51, 1, 3, 8),
                     fp_d(53, 1, 3, 8), fp_d(55, 1, 3, 8),
                     fp_a(63, 1, 2, 3, 4, 29),
                     fp_x(583, 1, 0, 0), fp_x(711, 0, 0, 0)):
            with self.assertRaises(UnknownInstruction) as ctx:
                decode(word, BASE + 8)
            self.assertEqual(ctx.exception.address, BASE + 8)
            self.assertEqual(ctx.exception.word, word)

    def test_load_store_single_and_double(self):
        memory = bytearray(64)
        memory[16:20] = struct.pack(">f", -1.5)
        memory[24:32] = struct.pack(">d", 3.25)
        words = [
            d(14, 3, 0, 16),
            fp_d(48, 1, 3, 0),        # lfs f1 = -1.5
            fp_d(50, 2, 3, 8),        # lfd f2 = 3.25
            fp_d(52, 2, 3, 24),       # stfs f2 at 40
            fp_d(54, 1, 3, 32),       # stfd f1 at 48
            BLR,
        ]
        got = self.compare(words, [0.0] * 4, bytes(memory))
        self.assertEqual(int(got["fpr1"], 16), bits(-1.5))
        self.assertEqual(int(got["fpr2"], 16), bits(3.25))

    def test_double_arithmetic_boundaries(self):
        fpr = [0.0] * 16
        fpr[1] = 1.5
        fpr[2] = -2.25
        fpr[3] = 1e308
        fpr[4] = 1e-308
        fpr[5] = -0.0
        words = [
            fp_a(63, 6, 1, 2, 0, 21),   # fadd -0.75
            fp_a(63, 7, 1, 2, 0, 20),   # fsub 3.75
            fp_a(63, 8, 1, 0, 2, 25),   # fmul -3.375
            fp_a(63, 9, 1, 2, 0, 18),   # fdiv
            fp_a(63, 10, 3, 3, 0, 21),  # overflow to +inf
            fp_a(63, 11, 4, 4, 0, 18),  # 1.0
            fp_a(63, 12, 5, 5, 0, 21),  # -0 + -0 = -0
            fp_a(63, 13, 1, 5, 0, 18),  # 1.5 / -0 = -inf
            fp_x(72, 14, 0, 1),         # fmr
            fp_x(40, 15, 0, 2),         # fneg 2.25
            BLR,
        ]
        got = self.compare(words, fpr)
        self.assertEqual(int(got["fpr6"], 16), bits(-0.75))
        self.assertEqual(int(got["fpr10"], 16), bits(math.inf))
        self.assertEqual(int(got["fpr12"], 16), bits(-0.0))
        self.assertEqual(int(got["fpr13"], 16), bits(-math.inf))

    def test_single_arithmetic_rounds_to_single(self):
        fpr = [0.0] * 16
        fpr[1] = f32(1.0) + 2.0 ** -24   # halfway in single
        fpr[2] = f32(0.1)
        fpr[3] = 3.0e38
        words = [
            fp_a(59, 4, 2, 2, 0, 21),   # fadds
            fp_a(59, 5, 2, 0, 2, 25),   # fmuls
            fp_a(59, 6, 3, 3, 0, 21),   # single overflow to +inf
            fp_a(63, 7, 2, 2, 0, 21),   # double keeps full precision
            fp_x(12, 8, 0, 7),          # frsp rounds back to single
            BLR,
        ]
        got = self.compare(words, fpr)
        self.assertEqual(int(got["fpr6"], 16), bits(math.inf))
        self.assertEqual(int(got["fpr8"], 16), int(got["fpr4"], 16))

    def test_compare_and_unordered(self):
        fpr = [0.0] * 16
        fpr[1] = -1.0
        fpr[2] = 2.0
        fpr[3] = math.nan
        fpr[4] = -0.0
        words = [
            fcmp(0, 0, 1, 2),          # less
            fcmp(0, 1, 2, 1),          # greater
            fcmp(32, 2, 4, 4),         # -0 == -0, equal
            fcmp(0, 3, 3, 1),          # NaN: unordered
            fcmp(0, 4, 1, 3),          # NaN other side: unordered
            BLR,
        ]
        got = self.compare(words, fpr)
        self.assertEqual([int(got[f"cr{i}"]) for i in range(5)],
                         [-1, 1, 0, 2, 2])

    def test_integer_conversions_and_rounding(self):
        fpr = [0.0] * 16
        fpr[1] = 2.5                   # round half to even: 2
        fpr[2] = 3.5                   # round half to even: 4
        fpr[3] = -2.9                  # truncate: -2
        fpr[4] = 1e30                  # saturate high
        fpr[5] = math.nan              # NaN: most negative
        fpr[6] = -1e30                 # saturate low, wide
        words = [
            fp_x(14, 7, 0, 1),         # fctiw
            fp_x(14, 8, 0, 2),         # fctiw
            fp_x(15, 9, 0, 3),         # fctiwz
            fp_x(15, 10, 0, 4),        # fctiwz saturate
            fp_x(15, 11, 0, 5),        # fctiwz NaN
            fp_x(815, 12, 0, 6),       # fctidz saturate low
            fp_x(846, 13, 0, 12),      # fcfid back to double
            fp_x(264, 14, 0, 3),       # fabs
            BLR,
        ]
        got = self.compare(words, fpr)
        self.assertEqual(int(got["fpr7"], 16), 2)
        self.assertEqual(int(got["fpr8"], 16), 4)
        self.assertEqual(int(got["fpr9"], 16), (-2) & MASK64)
        self.assertEqual(int(got["fpr10"], 16), (1 << 31) - 1)
        self.assertEqual(int(got["fpr11"], 16), (-(1 << 31)) & MASK64)
        self.assertEqual(int(got["fpr13"], 16), bits(float(-(1 << 63))))

    def test_record_form_traps_by_name(self):
        # The record form sets CR1 from FPSCR, which is not modelled
        # yet: it traps by name instead of guessing the field.
        words = [fp_a(63, 3, 1, 2, 0, 21, rc=1), BLR]
        got, out = run_generated(words, [bits(1.0), bits(2.0)], bytes(64))
        self.assertIn("trapped=1", out)
        self.assertIn("trap_reason=fpscr_record", out)


if __name__ == "__main__":
    unittest.main()
