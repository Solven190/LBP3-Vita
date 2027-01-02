"""Synthetic PPU integer VMX decode/lift tests.

Families are added in the order real code stops discovery on them.
Generated C++ is compiled with -Werror and compared against an
independent Python reference on boundary values. Vector registers
are compared as exact lane bits; VSCR SAT and CR6 are compared too.
No game data.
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


# Encoders, from the public VMX formats. VX: 11-bit xo. VC: Rc is
# bit 10 of the xo field, 10-bit xo below it. VA: 6-bit xo, vrc
# above it.
def vx(vd, va, vb, xo):
    return (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo


def vc(vd, va, vb, xo, rc=0):
    return vx(vd, va, vb, (rc << 10) | xo)


def va_form(vd, va, vb, vc_, xo):
    return ((4 << 26) | (vd << 21) | (va << 16) | (vb << 11)
            | (vc_ << 6) | xo)


def splat_imm(vd, sim, xo):
    return vx(vd, sim & 31, 0, xo)


def lanes_of(value_bytes):
    return list(struct.unpack(">4I", bytes(value_bytes)))


def bytes_of(lanes):
    return list(struct.pack(">4I", *lanes))


def elems(lanes, size, signed=False):
    raw = bytes_of(lanes)
    out = []
    for i in range(0, 16, size):
        out.append(int.from_bytes(raw[i:i + size], "big",
                                  signed=signed))
    return out


def pack_elems(values, size):
    raw = []
    for value in values:
        raw += list((value & ((1 << (8 * size)) - 1))
                    .to_bytes(size, "big"))
    return lanes_of(raw)


def clamp(value, size, signed):
    bits = 8 * size
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    return max(lo, min(hi, value)), not lo <= value <= hi


# mnemonic -> (element size, signed, operation on (a, b) or None)
ELEM_OPS = {}
for _name, _size, _signed in (
        ("vmaxub", 1, False), ("vmaxuh", 2, False),
        ("vmaxuw", 4, False), ("vmaxsb", 1, True),
        ("vmaxsh", 2, True), ("vmaxsw", 4, True),
        ("vminub", 1, False), ("vminuh", 2, False),
        ("vminuw", 4, False), ("vminsb", 1, True),
        ("vminsh", 2, True), ("vminsw", 4, True)):
    _oper = max if _name.startswith("vmax") else min
    ELEM_OPS[_name] = (_size, _signed,
                       lambda x, y, f=_oper: (f(x, y), False))
def _shift_ops():
    table = {}
    for name, size in (("vrlb", 1), ("vrlh", 2), ("vrlw", 4),
                       ("vslb", 1), ("vslh", 2), ("vslw", 4),
                       ("vsrb", 1), ("vsrh", 2), ("vsrw", 4),
                       ("vsrab", 1), ("vsrah", 2), ("vsraw", 4)):
        bits = 8 * size
        def oper(x, y, name=name, bits=bits):
            count = y & (bits - 1)
            if name.startswith("vrl"):
                return (((x << count) | (x >> ((bits - count)
                                                % bits)))
                        & ((1 << bits) - 1), False)
            if name.startswith("vsl"):
                return (x << count, False)
            if name.startswith("vsra"):
                signed = x - (1 << bits) if x >> (bits - 1) else x
                return (signed >> count, False)
            return (x >> count, False)
        table[name] = (size, False, oper)
    return table


def _addsub_ops():
    table = {}
    def modulo(sign):
        return lambda x, y: (x + sign * y, False)
    def sat_unsigned(sign, size):
        def oper(x, y):
            value = x + sign * y
            return clamp(value, size, False)
        return oper
    def sat_signed(sign, size):
        def oper(x, y):
            value = x + sign * y
            return clamp(value, size, True)
        return oper
    for name, size in (("vaddubm", 1), ("vadduhm", 2),
                       ("vadduwm", 4)):
        table[name] = (size, False, modulo(1))
    for name, size in (("vsububm", 1), ("vsubuhm", 2),
                       ("vsubuwm", 4)):
        table[name] = (size, False, modulo(-1))
    for name, size in (("vaddubs", 1), ("vadduhs", 2),
                       ("vadduws", 4)):
        table[name] = (size, False, sat_unsigned(1, size))
    for name, size in (("vsububs", 1), ("vsubuhs", 2),
                       ("vsubuws", 4)):
        table[name] = (size, False, sat_unsigned(-1, size))
    for name, size in (("vaddsbs", 1), ("vaddshs", 2),
                       ("vaddsws", 4)):
        table[name] = (size, True, sat_signed(1, size))
    for name, size in (("vsubsbs", 1), ("vsubshs", 2),
                       ("vsubsws", 4)):
        table[name] = (size, True, sat_signed(-1, size))
    table["vaddcuw"] = (4, False,
                        lambda x, y: ((x + y) >> 32, False))
    # Carry out of x + ~y + 1: 1 when no borrow.
    table["vsubcuw"] = (4, False,
                        lambda x, y: (1 if x >= y else 0, False))
    return table


ELEM_OPS.update(_addsub_ops())
ELEM_OPS.update(_shift_ops())
ELEM_OPS.update({
    "vand": (4, False, lambda x, y: (x & y, False)),
    "vandc": (4, False, lambda x, y: (x & ~y, False)),
    "vxor": (4, False, lambda x, y: (x ^ y, False)),
    "vnor": (4, False, lambda x, y: (~(x | y), False)),
})


def reference(words, vr_bits, memory=bytes(64)):
    """Execute the integer VMX subset.

    Returns (vr, sat, cr6_bits, memory)."""
    vr = [list(lanes) for lanes in vr_bits]
    vr += [[0] * 4 for _ in range(32 - len(vr))]
    mem = bytearray(memory)
    gpr = [0] * 32
    sat = False
    cr6 = 0
    for i, word in enumerate(words):
        ins = decode(word, BASE + 4 * i)
        m = ins.mnemonic.rstrip(".")
        o = ins.ops
        if m == "blr":
            break
        elif m == "addi":
            gpr[o["rt"]] = ((gpr[o["ra"]] if o["ra"] else 0)
                            + o["si"]) & ((1 << 64) - 1)
        elif m in ("lvlx", "lvlxl", "lvrx", "lvrxl",
                   "stvlx", "stvlxl", "stvrx", "stvrxl"):
            ea = (gpr[o["ra"]] if o["ra"] else 0) + gpr[o["rb"]]
            k = ea & 15
            raw = bytes_of(vr[o["vrt"]])
            if m.startswith("lvl"):
                part = list(mem[ea:ea + 16 - k]) + [0] * k
                vr[o["vrt"]] = lanes_of(part)
            elif m.startswith("lvr"):
                part = [0] * (16 - k) + list(mem[ea - k:ea])
                vr[o["vrt"]] = lanes_of(part)
            elif m.startswith("stvl"):
                mem[ea:ea + 16 - k] = bytes(raw[:16 - k])
            else:
                mem[ea - k:ea] = bytes(raw[16 - k:])
        elif m in ("vspltisb", "vspltish", "vspltisw"):
            size = {"vspltisb": 1, "vspltish": 2, "vspltisw": 4}[m]
            vr[o["vrt"]] = pack_elems([o["sim"]] * (16 // size), size)
        elif m in ("vspltb", "vsplth", "vspltw"):
            size = {"vspltb": 1, "vsplth": 2, "vspltw": 4}[m]
            value = elems(vr[o["vrb"]], size)[o["uim"]]
            vr[o["vrt"]] = pack_elems([value] * (16 // size), size)
        elif m in ("vcfux", "vcfsx", "vctuxs", "vctsxs"):
            out = []
            for lane in vr[o["vrb"]]:
                if m in ("vcfux", "vcfsx"):
                    value = lane if m == "vcfux" else (
                        lane - (1 << 32) if lane >> 31 else lane)
                    exact = value / (1 << o["uim"])
                    out.append(struct.unpack(
                        ">I", struct.pack(">f", exact))[0])
                else:
                    f = struct.unpack(">f", struct.pack(">I", lane))[0]
                    scaled = f * (1 << o["uim"])
                    if math.isnan(scaled):
                        out.append(0)
                        continue
                    lo, hi = ((0, (1 << 32) - 1) if m == "vctuxs"
                              else (-(1 << 31), (1 << 31) - 1))
                    value = math.trunc(scaled) if math.isfinite(
                        scaled) else (hi if scaled > 0 else lo)
                    if not lo <= value <= hi:
                        sat = True
                        value = max(lo, min(hi, value))
                    out.append(value & 0xFFFFFFFF)
            vr[o["vrt"]] = out
        elif m in ("vsel", "vperm", "vsldoi"):
            a = bytes_of(vr[o["vra"]])
            b = bytes_of(vr[o["vrb"]])
            if m == "vsel":
                c = bytes_of(vr[o["vrc"]])
                out = [(x & ~z & 0xFF) | (y & z)
                       for x, y, z in zip(a, b, c)]
            elif m == "vperm":
                c = bytes_of(vr[o["vrc"]])
                out = [(a[z & 31] if z & 31 < 16 else b[(z & 31) - 16])
                       for z in c]
            else:
                out = (a + b)[o["shb"]:o["shb"] + 16]
            vr[o["vrt"]] = lanes_of(out)
        elif m in ("lvebx", "lvehx", "lvewx", "stvebx", "stvehx",
                   "stvewx", "lvsl", "lvsr"):
            ea = (gpr[o["ra"]] if o["ra"] else 0) + gpr[o["rb"]]
            if m in ("lvsl", "lvsr"):
                base = (ea & 15) if m == "lvsl" else 16 - (ea & 15)
                vr[o["vrt"]] = lanes_of([(base + i) & 31
                                         for i in range(16)])
            else:
                size = {"b": 1, "h": 2, "w": 4}[m[3] if m[0] == "l"
                                                 else m[4]]
                at = ea & ~(size - 1)
                index = (ea & 15) // size
                if m.startswith("lv"):
                    values = elems(vr[o["vrt"]], size)
                    values[index] = int.from_bytes(
                        mem[at:at + size], "big")
                    vr[o["vrt"]] = pack_elems(values, size)
                else:
                    value = elems(vr[o["vrt"]], size)[index]
                    mem[at:at + size] = value.to_bytes(size, "big")
        elif m in ("vsl", "vsr", "vslo", "vsro"):
            a = bytes_of(vr[o["vra"]])
            last = bytes_of(vr[o["vrb"]])[15]
            if m in ("vsl", "vsr"):
                count = last & 7
                value = int.from_bytes(bytes(a), "big")
                value = (value << count) if m == "vsl" else \
                    (value >> count)
                vr[o["vrt"]] = lanes_of(
                    list((value & ((1 << 128) - 1))
                         .to_bytes(16, "big")))
            else:
                count = (last >> 3) & 15
                out = (a[count:] + [0] * count) if m == "vslo" \
                    else ([0] * count + a[:16 - count])
                vr[o["vrt"]] = lanes_of(out)
        elif m.startswith("vcmp"):
            size = {"b": 1, "h": 2, "w": 4}.get(m[-1], 4)
            signed = m[-2] == "s" and not m.endswith("fp")
            a = elems(vr[o["vra"]], size, signed)
            b = elems(vr[o["vrb"]], size, signed)
            out = []
            for x, y in zip(a, b):
                if m.endswith("fp"):
                    x = struct.unpack(">f", struct.pack(">I", x))[0]
                    y = struct.unpack(">f", struct.pack(">I", y))[0]
                if "equ" in m or m == "vcmpeqfp":
                    hit = x == y
                elif "ge" in m:
                    hit = x >= y
                else:
                    hit = x > y
                out.append((1 << (8 * size)) - 1 if hit else 0)
            vr[o["vrt"]] = pack_elems(out, size)
            if ins.mnemonic.endswith("."):
                cr6 = (8 if all(out) else 0) | (2 if not any(out)
                                                 else 0)
        elif m in ("vmhaddshs", "vmhraddshs", "vmladduhm",
                   "vmsumubm", "vmsummbm", "vmsumuhm", "vmsumuhs",
                   "vmsumshm", "vmsumshs"):
            if m in ("vmhaddshs", "vmhraddshs"):
                a = elems(vr[o["vra"]], 2, True)
                b = elems(vr[o["vrb"]], 2, True)
                c = elems(vr[o["vrc"]], 2, True)
                out = []
                for x, y, z in zip(a, b, c):
                    prod = x * y + (0x4000 if m == "vmhraddshs"
                                    else 0)
                    value, clamped = clamp((prod >> 15) + z, 2, True)
                    sat = sat or clamped
                    out.append(value)
                vr[o["vrt"]] = pack_elems(out, 2)
            elif m == "vmladduhm":
                a = elems(vr[o["vra"]], 2)
                b = elems(vr[o["vrb"]], 2)
                c = elems(vr[o["vrc"]], 2)
                vr[o["vrt"]] = pack_elems(
                    [(x * y + z) & 0xFFFF
                     for x, y, z in zip(a, b, c)], 2)
            else:
                size = 1 if m in ("vmsumubm", "vmsummbm") else 2
                a_signed = m in ("vmsummbm", "vmsumshm", "vmsumshs")
                b_signed = m in ("vmsumshm", "vmsumshs")
                a = elems(vr[o["vra"]], size, a_signed)
                b = elems(vr[o["vrb"]], size, b_signed)
                c = elems(vr[o["vrc"]], 4, m == "vmsumshs")
                group = 4 // size
                out = []
                for i in range(4):
                    total = c[i] + sum(
                        a[group * i + j] * b[group * i + j]
                        for j in range(group))
                    if m in ("vmsumuhs", "vmsumshs"):
                        total, clamped = clamp(
                            total, 4, m == "vmsumshs")
                        sat = sat or clamped
                    out.append(total)
                vr[o["vrt"]] = pack_elems(out, 4)
        elif m in ("vmuloub", "vmulouh", "vmulosb", "vmulosh",
                   "vmuleub", "vmuleuh", "vmulesb", "vmulesh"):
            size = 1 if m[-1] == "b" else 2
            signed = m[-2] == "s"
            start = 1 if m[4] == "o" else 0
            a = elems(vr[o["vra"]], size, signed)[start::2]
            b = elems(vr[o["vrb"]], size, signed)[start::2]
            vr[o["vrt"]] = pack_elems(
                [x * y for x, y in zip(a, b)], size * 2)
        elif m in ("vpkuhum", "vpkuwum", "vpkuhus", "vpkuwus",
                   "vpkshus", "vpkswus", "vpkshss", "vpkswss",
                   "vpkpx"):
            if m == "vpkpx":
                out = []
                for lane in vr[o["vra"]] + vr[o["vrb"]]:
                    out.append((((lane >> 24) & 0x80) << 8)
                               | (((lane >> 16) & 0xF8) << 7)
                               | (((lane >> 8) & 0xF8) << 2)
                               | ((lane & 0xF8) >> 3))
                vr[o["vrt"]] = pack_elems(out, 2)
            else:
                size = 2 if m[5] == "h" else 4
                signed_in = m[4] == "s"
                signed_out = m[6] == "s"
                saturate = m.endswith("s")
                out = []
                for reg in (o["vra"], o["vrb"]):
                    for value in elems(vr[reg], size, signed_in):
                        if saturate:
                            value, clamped = clamp(
                                value, size // 2, signed_out)
                            sat = sat or clamped
                        out.append(value)
                vr[o["vrt"]] = pack_elems(out, size // 2)
        elif m in ("vmrghb", "vmrghh", "vmrghw",
                   "vmrglb", "vmrglh", "vmrglw"):
            size = {"b": 1, "h": 2, "w": 4}[m[-1]]
            a = elems(vr[o["vra"]], size)
            b = elems(vr[o["vrb"]], size)
            half = len(a) // 2
            start = 0 if m[4] == "h" else half
            out = []
            for i in range(half):
                out += [a[start + i], b[start + i]]
            vr[o["vrt"]] = pack_elems(out, size)
        elif m in ELEM_OPS:
            size, signed, oper = ELEM_OPS[m]
            a = elems(vr[o["vra"]], size, signed)
            b = elems(vr[o["vrb"]], size, signed)
            out = []
            for x, y in zip(a, b):
                value, clamped = oper(x, y)
                sat = sat or clamped
                out.append(value)
            vr[o["vrt"]] = pack_elems(out, size)
        else:
            raise AssertionError(f"reference lacks {m}")
    return vr, sat, cr6, bytes(mem)


def run_generated(words, vr_bits, memory=bytes(64)):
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
    lbp3::GuestMemory memory(64);
    unsigned char bytes[] = {{{mem_init}}};
    for (std::size_t i = 0; i < sizeof(bytes); ++i)
        memory.data(0)[i] = bytes[i];
    lbp3::PpuState s;
{init}
    lbp3::guest::lifted(s, memory);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 4; ++j)
            std::printf("vr%d_%d=%08x\\n", i, j, s.vr[i][j]);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("sat=%d\\n", s.vscr_sat ? 1 : 0);
    std::printf("cr6=%u\\n", s.cr_bits[6]);
    std::printf("mem=");
    for (std::size_t i = 0; i < 64; ++i)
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


class VmxIntTests(unittest.TestCase):
    def compare(self, words, vr_bits, memory=bytes(64)):
        want_vr, want_sat, want_cr6, want_mem = reference(
            words, vr_bits, memory)
        got, out = run_generated(words, vr_bits, memory)
        self.assertEqual(got["mem"], want_mem.hex())
        self.assertIn("trapped=0", out)
        for i in range(16):
            for j in range(4):
                self.assertEqual(int(got[f"vr{i}_{j}"], 16),
                                 want_vr[i][j], f"vr{i} lane {j}")
        self.assertEqual(int(got["sat"]), 1 if want_sat else 0)
        self.assertEqual(int(got["cr6"]), want_cr6)
        return got

    def test_splat_immediate_boundaries(self):
        # sim is a signed 5-bit value in the vra field; vrb is zero.
        for xo, name in ((780, "vspltisb"), (844, "vspltish"),
                         (908, "vspltisw")):
            ins = decode(splat_imm(3, -16, xo), BASE)
            self.assertEqual(ins.mnemonic, name)
            self.assertEqual(ins.ops["sim"], -16)
            with self.assertRaises(UnknownInstruction):
                decode(vx(3, 0, 1, xo), BASE)  # vrb must be zero
        vr = [[0xFFFFFFFF] * 4 for _ in range(16)]
        words = [
            splat_imm(1, 0, 908),     # zero word vector
            splat_imm(2, -1, 780),    # 0xff bytes
            splat_imm(3, 15, 844),    # 0x000f halfwords
            splat_imm(4, -16, 908),   # 0xfffffff0 words
            splat_imm(5, -16, 780),   # 0xf0 bytes
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr1_0"], 16), 0)
        self.assertEqual(int(got["vr2_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["vr3_0"], 16), 0x000F000F)
        self.assertEqual(int(got["vr4_0"], 16), 0xFFFFFFF0)
        self.assertEqual(int(got["vr5_0"], 16), 0xF0F0F0F0)

    def test_cell_left_right_load_store(self):
        # lvlx takes bytes from EA to the quadword end into the
        # leftmost bytes, zero elsewhere; lvrx takes bytes from
        # the quadword start to EA-1 into the rightmost bytes.
        # Together with vor they make an unaligned load. Stores
        # write the matching parts only.
        def ls(vd, ra, rb, xo):
            return ((31 << 26) | (vd << 21) | (ra << 16)
                    | (rb << 11) | (xo << 1))
        for xo, name in ((519, "lvlx"), (775, "lvlxl"),
                         (551, "lvrx"), (807, "lvrxl"),
                         (647, "stvlx"), (903, "stvlxl"),
                         (679, "stvrx"), (935, "stvrxl")):
            self.assertEqual(decode(ls(1, 3, 4, xo), BASE).mnemonic,
                             name)
        memory = bytes(range(64))
        vr = [[0] * 4 for _ in range(16)]
        vr[5] = lanes_of(range(0xA0, 0xB0))
        words = [
            d(14, 3, 0, 20),          # EA 20, offset 4
            d(14, 4, 0, 0),
            ls(1, 3, 4, 519),         # lvlx v1: mem[20..32], 0 x4
            d(14, 3, 0, 36),
            ls(2, 3, 4, 551),         # lvrx v2: 0 x12, mem[32..36]
            d(14, 3, 0, 16),
            ls(3, 3, 4, 519),         # aligned lvlx = whole quad
            ls(4, 3, 4, 551),         # aligned lvrx = zero
            d(14, 3, 0, 52),
            ls(5, 3, 4, 647),         # stvlx: mem[52..64] = a0..ab
            d(14, 3, 0, 36),
            ls(5, 3, 4, 679),         # stvrx: mem[32..36] = ac..af
            BLR,
        ]
        got = self.compare(words, vr, memory)
        self.assertEqual(int(got["vr1_0"], 16), 0x14151617)
        self.assertEqual(int(got["vr1_3"], 16), 0)
        self.assertEqual(int(got["vr2_3"], 16), 0x20212223)
        self.assertEqual(int(got["vr4_0"], 16), 0)

    def test_splat_register_boundaries(self):
        # uim element index in the vra field, source in vrb; the
        # unused high bits of the index field must be zero.
        for xo, name, bad in ((524, "vspltb", 16), (588, "vsplth", 8),
                              (652, "vspltw", 4)):
            ins = decode(vx(3, 0, 4, xo), BASE)
            self.assertEqual(ins.mnemonic, name)
            self.assertEqual(ins.ops["uim"], 0)
            with self.assertRaises(UnknownInstruction):
                decode(vx(3, bad, 4, xo), BASE)
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = lanes_of(range(16))
        words = [
            vx(2, 15, 1, 524),   # byte 15 = 0x0f everywhere
            vx(3, 0, 1, 588),    # halfword 0 = 0x0001
            vx(4, 3, 1, 652),    # word 3 = 0x0c0d0e0f
            vx(1, 2, 1, 652),    # aliasing: splat own word 2
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr2_0"], 16), 0x0F0F0F0F)
        self.assertEqual(int(got["vr3_0"], 16), 0x00010001)
        self.assertEqual(int(got["vr4_0"], 16), 0x0C0D0E0F)
        self.assertEqual(int(got["vr1_0"], 16), 0x08090A0B)

    def test_convert_fixed_float_boundaries(self):
        # uim scale in the vra field, source vrb. From-fixed
        # divides by 2^uim rounding to nearest even; to-fixed
        # multiplies, truncates toward zero and saturates, setting
        # VSCR SAT. NaN converts to zero in this model.
        for xo, name in ((778, "vcfux"), (842, "vcfsx"),
                         (906, "vctuxs"), (970, "vctsxs")):
            ins = decode(vx(3, 5, 4, xo), BASE)
            self.assertEqual(ins.mnemonic, name)
            self.assertEqual(ins.ops["uim"], 5)
        def fbits(v):
            return struct.unpack(">I", struct.pack(">f", v))[0]
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = [0, 1, 0xFFFFFFFF, 0x80000000]
        vr[2] = [fbits(v) for v in (1.9, -1.9, math.inf, math.nan)]
        vr[3] = [fbits(v) for v in (3.0e9, -3.0e9, 0.5, -0.5)]
        words = [
            vx(4, 0, 1, 778),    # vcfux scale 0
            vx(5, 1, 1, 842),    # vcfsx scale 1
            vx(6, 0, 2, 970),    # vctsxs: 1, -1, max, 0
            vx(7, 0, 3, 906),    # vctuxs: 3e9, 0 sat, 0, 0
            vx(8, 2, 2, 970),    # vctsxs scale 2: 7, -7, max, 0
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr6_0"], 16), 1)
        self.assertEqual(int(got["vr6_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["vr6_2"], 16), 0x7FFFFFFF)
        self.assertEqual(int(got["vr6_3"], 16), 0)
        self.assertEqual(int(got["sat"]), 1)

    def test_max_min_boundaries(self):
        table = {2: "vmaxub", 66: "vmaxuh", 130: "vmaxuw",
                 258: "vmaxsb", 322: "vmaxsh", 386: "vmaxsw",
                 514: "vminub", 578: "vminuh", 642: "vminuw",
                 770: "vminsb", 834: "vminsh", 898: "vminsw"}
        for xo, name in table.items():
            self.assertEqual(decode(vx(3, 1, 2, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = lanes_of([0x80, 0x7F, 0xFF, 0x00] * 4)
        vr[2] = lanes_of([0x7F, 0x80, 0x00, 0xFF] * 4)
        vr[3] = [0x80000000, 0x7FFFFFFF, 0xFFFFFFFF, 0]
        vr[4] = [0x7FFFFFFF, 0x80000000, 0, 0xFFFFFFFF]
        words = [vx(5, 1, 2, 2),     # vmaxub
                 vx(6, 1, 2, 258),   # vmaxsb: sign matters
                 vx(7, 1, 2, 770),   # vminsb
                 vx(8, 3, 4, 386),   # vmaxsw
                 vx(9, 3, 4, 642),   # vminuw
                 vx(10, 3, 4, 66),   # vmaxuh
                 BLR]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr5_0"], 16), 0x8080FFFF)
        self.assertEqual(int(got["vr6_0"], 16), 0x7F7F0000)
        self.assertEqual(int(got["vr8_0"], 16), 0x7FFFFFFF)

    def test_select_permute_shift_double(self):
        self.assertEqual(decode(va_form(3, 1, 2, 4, 42), BASE)
                         .mnemonic, "vsel")
        self.assertEqual(decode(va_form(3, 1, 2, 4, 43), BASE)
                         .mnemonic, "vperm")
        ins = decode(va_form(3, 1, 2, 15, 44), BASE)
        self.assertEqual((ins.mnemonic, ins.ops["shb"]),
                         ("vsldoi", 15))
        with self.assertRaises(UnknownInstruction):
            decode(va_form(3, 1, 2, 16, 44), BASE)  # SHB high bit
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = lanes_of(range(16))
        vr[2] = lanes_of(range(16, 32))
        vr[3] = lanes_of([0xFF, 0x00, 0xF0, 0x0F] * 4)
        vr[4] = lanes_of([31, 0, 16, 15] + [0xE0] * 12)
        words = [
            va_form(5, 1, 2, 3, 42),    # vsel
            va_form(6, 1, 2, 4, 43),    # vperm, high bits ignored
            va_form(7, 1, 2, 0, 44),    # vsldoi 0 = vra
            va_form(8, 1, 2, 15, 44),   # vsldoi 15
            va_form(1, 1, 2, 4, 43),    # aliasing destination
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr6_0"], 16), 0x1F00100F)
        self.assertEqual(int(got["vr8_0"], 16), 0x0F101112)

    def test_logic_family(self):
        for xo, name in ((1028, "vand"), (1092, "vandc"),
                         (1220, "vxor"), (1284, "vnor")):
            self.assertEqual(decode(vx(3, 1, 2, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = [0xFF00FF00, 0xAAAAAAAA, 0, 0xFFFFFFFF]
        vr[2] = [0x0FF00FF0, 0x55555555, 0xFFFFFFFF, 0]
        words = [vx(3, 1, 2, 1028), vx(4, 1, 2, 1092),
                 vx(5, 1, 2, 1220), vx(6, 1, 2, 1284), BLR]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr3_0"], 16), 0x0F000F00)
        self.assertEqual(int(got["vr5_1"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["vr6_2"], 16), 0)

    def test_shift_rotate_family(self):
        table = {4: "vrlb", 68: "vrlh", 132: "vrlw",
                 260: "vslb", 324: "vslh", 388: "vslw",
                 452: "vsl", 516: "vsrb", 580: "vsrh", 644: "vsrw",
                 708: "vsr", 772: "vsrab", 836: "vsrah",
                 900: "vsraw", 1036: "vslo", 1100: "vsro"}
        for xo, name in table.items():
            self.assertEqual(decode(vx(3, 1, 2, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = lanes_of(range(16))
        vr[2] = [0x01020304, 0xFF000000, 31, 32]  # counts, masked
        vr[3] = [0x80000000, 0xFF000000, 0x7FFFFFFF, 0xFFFFFFFF]
        vr[4] = lanes_of([0] * 15 + [0x2B])  # octet 5, bits 3
        words = [
            vx(5, 1, 2, 388),    # vslw
            vx(6, 3, 2, 900),    # vsraw sign fills
            vx(7, 1, 2, 4),      # vrlb
            vx(8, 1, 4, 452),    # vsl by 3 bits
            vx(9, 1, 4, 708),    # vsr by 3 bits
            vx(10, 1, 4, 1036),  # vslo by 5 octets
            vx(11, 1, 4, 1100),  # vsro by 5 octets
            vx(12, 3, 2, 644),   # vsrw logical
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr10_0"], 16), 0x05060708)
        self.assertEqual(int(got["vr11_3"], 16), 0x0708090A)

    def test_element_load_store_and_shift_controls(self):
        def ls(vd, ra, rb, xo):
            return ((31 << 26) | (vd << 21) | (ra << 16)
                    | (rb << 11) | (xo << 1))
        for xo, name in ((7, "lvebx"), (39, "lvehx"), (71, "lvewx"),
                         (135, "stvebx"), (167, "stvehx"),
                         (199, "stvewx"), (6, "lvsl"), (38, "lvsr")):
            self.assertEqual(decode(ls(1, 3, 4, xo), BASE).mnemonic,
                             name)
        memory = bytes(range(64))
        vr = [[0xFFFFFFFF] * 4 for _ in range(16)]
        vr[5] = lanes_of(range(0xA0, 0xB0))
        words = [
            d(14, 3, 0, 21),
            d(14, 4, 0, 0),
            ls(1, 3, 4, 7),      # lvebx v1 byte5 = mem[21], rest ff
            d(14, 3, 0, 38),
            ls(2, 3, 4, 39),     # lvehx v2 half3 = mem[38..40]
            d(14, 3, 0, 47),
            ls(3, 3, 4, 71),     # lvewx v3 word3 = mem[44..48]
            d(14, 3, 0, 53),
            ls(5, 3, 4, 135),    # stvebx mem[53] = byte5 a5
            d(14, 3, 0, 59),
            ls(5, 3, 4, 199),    # stvewx mem[56..60] = word3
            d(14, 3, 0, 37),
            ls(6, 3, 4, 6),      # lvsl offset 5
            ls(7, 3, 4, 38),     # lvsr offset 5
            BLR,
        ]
        got = self.compare(words, vr, memory)
        self.assertEqual(int(got["vr1_1"], 16), 0xFF15FFFF)
        self.assertEqual(int(got["vr6_0"], 16), 0x05060708)
        self.assertEqual(int(got["vr7_0"], 16), 0x0B0C0D0E)

    def test_compare_family_and_cr6(self):
        table = {6: "vcmpequb", 70: "vcmpequh", 134: "vcmpequw",
                 518: "vcmpgtub", 582: "vcmpgtuh", 646: "vcmpgtuw",
                 774: "vcmpgtsb", 838: "vcmpgtsh", 902: "vcmpgtsw",
                 198: "vcmpeqfp", 454: "vcmpgefp", 710: "vcmpgtfp"}
        for xo, name in table.items():
            self.assertEqual(decode(vc(3, 1, 2, xo), BASE).mnemonic,
                             name)
            self.assertEqual(decode(vc(3, 1, 2, xo, rc=1), BASE)
                             .mnemonic, name + ".")
        # vcmpbfp bounds form stays unknown, named.
        with self.assertRaises(UnknownInstruction):
            decode(vc(3, 1, 2, 966), BASE)
        def fbits(v):
            return struct.unpack(">I", struct.pack(">f", v))[0]
        vr = [[0] * 4 for _ in range(16)]
        vr[1] = lanes_of([0x80, 0x7F, 0xFF, 0x00] * 4)
        vr[2] = lanes_of([0x7F, 0x80, 0x00, 0xFF] * 4)
        vr[3] = [fbits(v) for v in (1.5, -2.0, math.nan, 3.0)]
        vr[4] = [fbits(v) for v in (1.5, -3.0, 4.0, 3.0)]
        words = [
            vc(5, 1, 2, 518),        # vcmpgtub
            vc(6, 1, 2, 774),        # vcmpgtsb sign matters
            vc(7, 3, 4, 454),        # vcmpgefp, NaN false
            vc(8, 3, 4, 198),        # vcmpeqfp
            vc(9, 4, 4, 454, rc=1),  # all true: CR6 LT
            BLR,
        ]
        got = self.compare(words, vr)
        self.assertEqual(int(got["vr5_0"], 16), 0xFF00FF00)
        self.assertEqual(int(got["vr6_0"], 16), 0x00FF00FF)
        self.assertEqual(int(got["vr7_0"], 16), 0xFFFFFFFF)
        self.assertEqual(int(got["vr7_2"], 16), 0)
        self.assertEqual(int(got["cr6"]), 8)
        # All false dotted compare sets CR6 EQ.
        words = [vc(9, 1, 1, 518, rc=1), BLR]
        got = self.compare(words, vr)
        self.assertEqual(int(got["cr6"]), 2)

    def test_merge_family(self):
        # vmrghb/hh/hw interleave the high half of vra and vrb
        # element by element; vmrglb/lh/lw the low half. The
        # result alternates vra, vrb; aliasing a source is safe.
        for xo, name in ((12, "vmrghb"), (76, "vmrghh"),
                         (140, "vmrghw"), (268, "vmrglb"),
                         (332, "vmrglh"), (396, "vmrglw")):
            self.assertEqual(decode(vx(2, 0, 1, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[0] = lanes_of(range(16))
        vr[1] = lanes_of(range(0x80, 0x90))
        words = [vx(2 + i, 0, 1, xo) for i, xo in
                 enumerate((12, 76, 140, 268, 332, 396))]
        words += [vx(0, 0, 1, 140), BLR]  # aliasing destination
        got = self.compare(words, vr)
        # vmrghw of 00010203.. with 80818283.. -> 00010203 80818283
        self.assertEqual(int(got["vr4_0"], 16), 0x00010203)
        self.assertEqual(int(got["vr4_1"], 16), 0x80818283)
        self.assertEqual(int(got["vr0_0"], 16), 0x00010203)

    def test_add_subtract_family(self):
        # Modulo forms wrap, saturate forms clamp and set VSCR
        # SAT, carry forms write the per-word carry out.
        encodings = {
            0: "vaddubm", 64: "vadduhm", 128: "vadduwm",
            384: "vaddcuw", 512: "vaddubs", 576: "vadduhs",
            640: "vadduws", 768: "vaddsbs", 832: "vaddshs",
            896: "vaddsws", 1024: "vsububm", 1088: "vsubuhm",
            1152: "vsubuwm", 1408: "vsubcuw", 1536: "vsububs",
            1600: "vsubuhs", 1664: "vsubuws", 1792: "vsubsbs",
            1856: "vsubshs", 1920: "vsubsws",
        }
        for xo, name in encodings.items():
            self.assertEqual(decode(vx(2, 0, 1, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[0] = [0xFF000180, 0x7FFF8001, 0xFFFFFFFF, 0x80000000]
        vr[1] = [0x0100FF80, 0x00017FFF, 0x00000001, 0xFFFFFFFF]
        words = [vx(2 + i % 13, 0, 1, xo)
                 for i, xo in enumerate(encodings)]
        words.append(BLR)
        got = self.compare(words, vr)
        self.assertEqual(int(got["sat"]), 1)
        # No clamp, no SAT: small values only.
        vr[0] = [1, 2, 3, 4]
        vr[1] = [1, 1, 1, 1]
        got = self.compare(words, vr)
        self.assertEqual(int(got["sat"]), 0)

    def test_pack_family(self):
        # Pack narrows vra elements into the first half of the
        # result and vrb elements into the second half. Modulo
        # truncates; saturate clamps and sets VSCR SAT. vpkpx
        # takes the high bits of each ARGB8888 pixel.
        encodings = {14: "vpkuhum", 78: "vpkuwum", 142: "vpkuhus",
                     206: "vpkuwus", 270: "vpkshus", 334: "vpkswus",
                     398: "vpkshss", 462: "vpkswss", 782: "vpkpx"}
        for xo, name in encodings.items():
            self.assertEqual(decode(vx(2, 0, 1, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[0] = [0xFF01807F, 0x7FFF8001, 0xFFFFFFFF, 0x80000000]
        vr[1] = [0x0100FF80, 0x00017FFF, 0x00000001, 0x80FF8040]
        words = [vx(2 + i, 0, 1, xo)
                 for i, xo in enumerate(encodings)]
        words += [vx(0, 0, 1, 78), BLR]  # aliasing destination
        got = self.compare(words, vr)
        self.assertEqual(int(got["sat"]), 1)
        # vpkpx of 0xFF01807F: A=1 R=0 G=16 B=15 -> 0x820F
        self.assertEqual(int(got["vr10_0"], 16) >> 16, 0x820F)

    def test_multiply_even_odd_family(self):
        # Even/odd multiplies take every second byte or halfword
        # and produce elements twice as wide.
        encodings = {8: "vmuloub", 72: "vmulouh", 264: "vmulosb",
                     328: "vmulosh", 520: "vmuleub", 584: "vmuleuh",
                     776: "vmulesb", 840: "vmulesh"}
        for xo, name in encodings.items():
            self.assertEqual(decode(vx(2, 0, 1, xo), BASE).mnemonic,
                             name)
        vr = [[0] * 4 for _ in range(16)]
        vr[0] = [0xFF01807F, 0x7FFF8001, 0xFFFFFFFF, 0x80000000]
        vr[1] = [0x0100FF80, 0x00017FFF, 0x00000001, 0x80FF8040]
        words = [vx(2 + i, 0, 1, xo)
                 for i, xo in enumerate(encodings)]
        words += [vx(0, 0, 1, 72), BLR]  # aliasing destination
        self.compare(words, vr)

    def test_multiply_sum_add_family(self):
        # VA multiply-add/sum: high halfword forms saturate,
        # multiply-sum accumulates byte/halfword products into
        # words, modulo or saturate.
        encodings = {32: "vmhaddshs", 33: "vmhraddshs",
                     34: "vmladduhm", 36: "vmsumubm",
                     37: "vmsummbm", 38: "vmsumuhm",
                     39: "vmsumuhs", 40: "vmsumshm",
                     41: "vmsumshs"}
        for xo, name in encodings.items():
            self.assertEqual(
                decode(va_form(3, 0, 1, 2, xo), BASE).mnemonic, name)
        vr = [[0] * 4 for _ in range(16)]
        vr[0] = [0x80007FFF, 0xFFFF0001, 0x7FFF7FFF, 0x80008000]
        vr[1] = [0x80007FFF, 0x0001FFFF, 0x7FFF0002, 0x8000FFFF]
        vr[2] = [0x00010002, 0x7FFFFFFF, 0xFFFFFFFF, 0x80000000]
        words = [va_form(3 + i, 0, 1, 2, xo)
                 for i, xo in enumerate(encodings)]
        words += [va_form(0, 0, 1, 2, 38), BLR]  # aliasing
        got = self.compare(words, vr)
        self.assertEqual(int(got["sat"]), 1)

if __name__ == "__main__":
    unittest.main()
