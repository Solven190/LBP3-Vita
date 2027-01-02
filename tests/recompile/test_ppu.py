"""Synthetic PPU decode/lift tests.

Generated C++ is compiled and run, then compared against a small
reference interpreter below on boundary values. No game data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from ppu_decode import UnknownInstruction, decode  # noqa: E402
from ppu_lift import lift_block  # noqa: E402

BASE = 0x10000
MASK = (1 << 64) - 1


# Encoders, from the public PowerPC formats.
def d(op, rt, ra, imm):
    return (op << 26) | (rt << 21) | (ra << 16) | (imm & 0xFFFF)


def x(xo, rt, ra, rb, rc=0):
    return (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1) | rc


def b_insn(offset, lk=0):
    return (18 << 26) | (offset & 0x03FFFFFC) | lk


def bc(bo, bi, offset, lk=0):
    return (16 << 26) | (bo << 21) | (bi << 16) | (offset & 0xFFFC) | lk


BLR = (19 << 26) | (20 << 21) | (16 << 1)
NOP = 0x60000000


def reference(words, gpr, memory):
    """Execute the supported subset; returns (gpr, cr, lr, ctr, trapped)."""
    gpr = list(gpr) + [0] * (32 - len(gpr))
    cr = [0] * 8
    lr = ctr = 0
    mem = bytearray(memory)
    pc = 0

    def s32(v):
        v &= 0xFFFFFFFF
        return v - (1 << 32) if v >> 31 else v

    def s64(v):
        v &= MASK
        return v - (1 << 64) if v >> 63 else v

    def cmp_cr(bf, a, b):
        cr[bf] = -1 if a < b else 1 if a > b else 0

    steps = 0
    while 0 <= pc < len(words):
        steps += 1
        assert steps < 10000, "reference loop runaway"
        addr = BASE + 4 * pc
        try:
            ins = decode(words[pc], addr)
        except UnknownInstruction:
            return gpr, cr, lr, ctr, True, bytes(mem)
        m = ins.mnemonic.rstrip(".")
        o = ins.ops
        nxt = pc + 1

        def src_ra():
            return gpr[o["ra"]] if o["ra"] else 0

        if m == "nop":
            pass
        elif m == "addi":
            gpr[o["rt"]] = (src_ra() + o["si"]) & MASK
        elif m == "addis":
            gpr[o["rt"]] = (src_ra() + (o["si"] << 16)) & MASK
        elif m in ("ori", "oris", "xori", "xoris", "andi", "andis"):
            v = o["ui"] << 16 if m.endswith("s") else o["ui"]
            a = gpr[o["ra"]]
            gpr[o["rt"]] = {"ori": a | v, "oris": a | v, "xori": a ^ v,
                            "xoris": a ^ v, "andi": a & v,
                            "andis": a & v}[m] & MASK
        elif m == "mulli":
            gpr[o["rt"]] = (s64(gpr[o["ra"]]) * o["si"]) & MASK
        elif m == "cmpi":
            a = s64(gpr[o["ra"]]) if o["l"] else s32(gpr[o["ra"]])
            cmp_cr(o["bf"], a, o["si"])
        elif m == "cmpli":
            a = gpr[o["ra"]] if o["l"] else gpr[o["ra"]] & 0xFFFFFFFF
            cmp_cr(o["bf"], a, o["ui"])
        elif m == "cmp":
            a = s64(gpr[o["ra"]]) if o["l"] else s32(gpr[o["ra"]])
            b = s64(gpr[o["rb"]]) if o["l"] else s32(gpr[o["rb"]])
            cmp_cr(o["bf"], a, b)
        elif m == "cmpl":
            a = gpr[o["ra"]] if o["l"] else gpr[o["ra"]] & 0xFFFFFFFF
            b = gpr[o["rb"]] if o["l"] else gpr[o["rb"]] & 0xFFFFFFFF
            cmp_cr(o["bf"], a, b)
        elif m in ("lbz", "lhz", "lwz", "ld", "lbzx", "lwzx"):
            size = {"lbz": 1, "lhz": 2, "lwz": 4, "ld": 8,
                    "lbzx": 1, "lwzx": 4}[m]
            if m in ("lbzx", "lwzx"):
                ea = (src_ra() + gpr[o["rb"]]) & 0xFFFFFFFF
            else:
                ea = (src_ra() + o.get("d", o.get("ds", 0))) & 0xFFFFFFFF
            if ea + size > len(mem):
                return gpr, cr, lr, ctr, True, bytes(mem)
            gpr[o["rt"]] = int.from_bytes(mem[ea:ea + size], "big")
        elif m in ("stb", "sth", "stw", "std", "stbx", "stwx"):
            size = {"stb": 1, "sth": 2, "stw": 4, "std": 8,
                    "stbx": 1, "stwx": 4}[m]
            if m in ("stbx", "stwx"):
                ea = (src_ra() + gpr[o["rb"]]) & 0xFFFFFFFF
            else:
                ea = (src_ra() + o.get("d", o.get("ds", 0))) & 0xFFFFFFFF
            if ea + size > len(mem):
                return gpr, cr, lr, ctr, True, bytes(mem)
            mem[ea:ea + size] = (gpr[o["rt"]] & ((1 << (8 * size)) - 1)
                                 ).to_bytes(size, "big")
        elif m in ("add", "subf", "and", "or", "xor", "nand", "nor",
                   "mullw", "slw", "srw", "sraw", "sld", "srd"):
            a, b = gpr[o["ra"]], gpr[o["rb"]]
            sh = b & 127
            gpr[o["rt"]] = {
                "add": a + b, "subf": b - a, "and": a & b, "or": a | b,
                "xor": a ^ b, "nand": ~(a & b), "nor": ~(a | b),
                "mullw": s32(a) * s32(b),
                "slw": ((a & 0xFFFFFFFF) << (sh & 31)) & 0xFFFFFFFF
                       if sh < 32 else 0,
                "srw": (a & 0xFFFFFFFF) >> (sh & 31) if sh < 32 else 0,
                "sraw": s32(a) >> (sh & 31 if sh < 32 else 31),
                "sld": (a << sh) if sh < 64 else 0,
                "srd": a >> sh if sh < 64 else 0,
            }[m] & MASK
        elif m == "rlwinm":
            v = gpr[o["ra"]] & 0xFFFFFFFF
            sh = o["sh"]
            v = ((v << sh) | (v >> ((32 - sh) & 31))) & 0xFFFFFFFF
            mask = 0
            for bit in range(32):
                if o["mb"] <= o["me"]:
                    inside = o["mb"] <= bit <= o["me"]
                else:
                    inside = bit >= o["mb"] or bit <= o["me"]
                if inside:
                    mask |= 1 << (31 - bit)
            gpr[o["rt"]] = v & mask
            if ins.mnemonic.endswith("."):
                cmp_cr(0, s32(gpr[o["rt"]]), 0)
        elif m == "mflr":
            gpr[o["rt"]] = lr
        elif m == "mfctr":
            gpr[o["rt"]] = ctr
        elif m == "mtlr":
            lr = gpr[o["rt"]]
        elif m == "mtctr":
            ctr = gpr[o["rt"]]
        elif m in ("b", "bl", "bc", "blr", "bclr", "bcctr"):
            if o.get("lk"):
                lr = addr + 4
            take = True
            if m in ("bc", "bclr", "bcctr"):
                bo, bi = o["bo"], o["bi"]
                if not bo & 4:
                    ctr = (ctr - 1) & MASK
                ctr_ok = bool(bo & 4) or ((ctr != 0) != bool(bo & 2))
                bit = [cr[bi // 4] < 0, cr[bi // 4] > 0,
                       cr[bi // 4] == 0, False][bi % 4]
                cond_ok = bool(bo & 16) or (bit if bo & 8 else not bit)
                take = ctr_ok and cond_ok
            if take:
                if m in ("b", "bl", "bc"):
                    nxt = (o["li"] - BASE) // 4
                    if not 0 <= nxt < len(words):
                        return gpr, cr, lr, ctr, False, bytes(mem)
                else:
                    return gpr, cr, lr, ctr, False, bytes(mem)
        else:
            raise AssertionError(f"reference lacks {m}")
        if ins.mnemonic.endswith(".") and m != "rlwinm":
            cmp_cr(0, s64(gpr[o["rt"]]), 0)
        pc = nxt
    return gpr, cr, lr, ctr, False, bytes(mem)


def run_generated(words, gpr, memory):
    source = lift_block(words, BASE, "lifted")
    init = "\n".join(f"    s.gpr[{i}] = {v}ULL;"
                     for i, v in enumerate(gpr) if v)
    mem_init = ", ".join(str(b) for b in memory)
    main = f"""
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
    for (int i = 0; i < 16; ++i) std::printf("gpr%d=%llu\\n", i,
        (unsigned long long)s.gpr[i]);
    for (int i = 0; i < 8; ++i) std::printf("cr%d=%d\\n", i, s.cr[i]);
    std::printf("lr=%llu ctr=%llu trapped=%d\\n",
        (unsigned long long)s.lr, (unsigned long long)s.ctr,
        s.trapped ? 1 : 0);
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
    tail = out.splitlines()[-2]
    return result, tail


class PpuTests(unittest.TestCase):
    def compare(self, words, gpr, memory):
        want_gpr, want_cr, want_lr, want_ctr, want_trap, want_mem = \
            reference(words, gpr, memory)
        got, tail = run_generated(words, gpr, memory)
        for i in range(16):
            self.assertEqual(int(got[f"gpr{i}"]), want_gpr[i], f"gpr{i}")
        for i in range(8):
            self.assertEqual(int(got[f"cr{i}"]), want_cr[i], f"cr{i}")
        self.assertIn(f"lr={want_lr} ctr={want_ctr} "
                      f"trapped={1 if want_trap else 0}", tail)
        self.assertEqual(got["mem"], want_mem.hex())

    def test_decode_known_and_unknown(self):
        self.assertEqual(decode(d(14, 3, 0, -5), BASE).mnemonic, "addi")
        self.assertEqual(decode(NOP, BASE).mnemonic, "nop")
        self.assertEqual(decode(BLR, BASE).mnemonic, "blr")
        self.assertEqual(decode(x(266, 3, 4, 5, rc=1), BASE).mnemonic, "add.")
        with self.assertRaises(UnknownInstruction) as ctx:
            decode(0x00000000, BASE + 8)
        self.assertEqual(ctx.exception.address, BASE + 8)
        self.assertEqual(ctx.exception.word, 0x00000000)
        self.assertIn("0x00000000", str(ctx.exception))

    def test_arithmetic_boundaries(self):
        words = [
            d(14, 3, 0, -1),          # r3 = -1
            d(15, 4, 0, 0x7FFF),      # r4 = 0x7fff0000
            d(24, 5, 4, 0xFFFF),      # ori r5 = 0x7fffffff (rt/ra swap)
            d(7, 6, 5, -2),           # mulli
            x(266, 7, 3, 5),          # add
            x(40, 8, 5, 3),           # subf r8 = r3 - r5
            x(235, 9, 5, 3),          # mullw INT32_MAX * -1
            d(14, 10, 0, 31),
            x(24, 5, 11, 10),         # slw r11 = r5 << 31
            d(14, 10, 0, 32),
            x(536, 3, 12, 10),        # srw r12 = r3 >> 32 -> 0
            x(792, 3, 13, 10),        # sraw r13 = -1 >> 32 -> -1
            d(28, 14, 3, 0),          # andi. -> 0, CR0 equal
            x(476, 3, 15, 3),         # nand r15 = ~(r3 & r3)
            BLR,
        ]
        self.compare(words, [0] * 16, bytes(64))

    def test_logical_x_form_destination(self):
        # Logical and register-shift X-forms name the destination
        # in the RA field and the first source in the RS field
        # (or RA,RS,RB), unlike arithmetic forms (add RT,RA,RB).
        # x() below takes the raw fields (xo, rs, ra, rb), so
        # x(444, 3, 4, 3) is mr r4,r3. Expected values are stated
        # directly, not through the reference interpreter.
        words = [
            d(14, 3, 0, 0x0F0F),     # r3 = 0x0f0f
            d(14, 5, 0, 0x00FF),     # r5 = 0x00ff
            x(444, 3, 4, 3),          # or r4 = r3 | r3 (mr r4,r3)
            x(28, 3, 6, 5),           # and r6 = r3 & r5
            x(316, 3, 7, 5),          # xor r7 = r3 ^ r5
            x(124, 3, 8, 5),          # nor r8 = ~(r3 | r5)
            x(476, 3, 9, 5),          # nand r9 = ~(r3 & r5)
            d(14, 10, 0, 4),          # r10 = 4
            x(24, 3, 11, 10),         # slw r11 = r3 << 4
            x(536, 3, 12, 10),        # srw r12 = r3 >> 4
            x(27, 3, 13, 10),         # sld r13 = r3 << 4
            x(539, 3, 14, 10),        # srd r14 = r3 >> 4
            d(14, 15, 0, -256),       # r15 = -256
            x(792, 15, 15, 10),       # sraw r15 = -256 >> 4 = -16
            BLR,
        ]
        got, _ = run_generated(words, [0] * 16, bytes(64))
        mask = (1 << 64) - 1
        want = {3: 0x0F0F, 4: 0x0F0F, 5: 0x00FF, 6: 0x000F,
                7: 0x0FF0, 8: (~0x0FFF) & mask, 9: (~0x000F) & mask,
                11: 0xF0F0, 12: 0x00F0, 13: 0xF0F0, 14: 0x00F0,
                15: (-16) & mask}
        for reg, value in want.items():
            self.assertEqual(int(got[f"gpr{reg}"]), value, f"gpr{reg}")

    def test_doubleword_register_shifts(self):
        # sld/srd shift the full 64 bits by the low 7 bits of rb;
        # a count of 64 or more gives zero. The word forms share
        # the 7-bit count, so 64 also zeroes slw/srw and sign-fills
        # sraw instead of wrapping to a small shift.
        self.assertEqual(decode(x(27, 3, 4, 5), BASE).mnemonic, "sld")
        self.assertEqual(decode(x(539, 3, 4, 5), BASE).mnemonic, "srd")
        words = [
            d(14, 3, 0, -1),          # r3 = all ones
            d(14, 4, 0, 63),
            x(27, 3, 5, 4),           # sld r5 = r3 << 63, top bit only
            x(539, 3, 6, 4),          # srd r6 = r3 >> 63 -> 1
            d(14, 4, 0, 64),
            x(27, 3, 7, 4),           # sld r7 = r3 << 64 -> 0
            x(539, 3, 8, 4),          # srd r8 = r3 >> 64 -> 0
            x(24, 3, 9, 4),           # slw r9 = r3 << 64 -> 0, not by 0
            x(536, 3, 10, 4),         # srw r10 = r3 >> 64 -> 0
            x(792, 3, 11, 4),         # sraw r11 = -1 >> 64 -> -1
            d(14, 4, 0, 127),
            x(539, 3, 12, 4),         # srd r12 = r3 >> 127 -> 0
            BLR,
        ]
        self.compare(words, [0] * 16, bytes(64))

    def test_compare_and_loop(self):
        # Sum 1..10 into r3 using CTR, then compare and branch.
        words = [
            d(14, 3, 0, 0),           # sum = 0
            d(14, 4, 0, 10),
            (31 << 26) | (4 << 21) | (9 << 16) | (467 << 1),  # mtctr r4
            d(14, 5, 0, 0),           # i = 0
            d(14, 5, 5, 1),           # loop: i += 1
            x(266, 3, 3, 5),          # sum += i
            bc(16, 0, -8),            # dec ctr, branch if ctr != 0
            d(11, 0, 3, 55),          # cmpi cr0, r3, 55 (bf=0 in rt field)
            bc(12, 2, 8),             # branch if eq, skip next
            d(14, 3, 0, -999),
            BLR,
        ]
        # cmpi encoding: bf in bits 23-25, L bit 21; rebuild properly.
        words[7] = (11 << 26) | (0 << 23) | (3 << 16) | 55
        self.compare(words, [0] * 16, bytes(64))

    def test_load_store_big_endian(self):
        memory = bytearray(64)
        memory[16:24] = bytes.fromhex("0102030405060708")
        words = [
            d(14, 3, 0, 16),
            d(32, 4, 3, 0),           # lwz r4 = 0x01020304
            d(34, 5, 3, 7),           # lbz r5 = 8
            (58 << 26) | (6 << 21) | (3 << 16) | 0,   # ld r6
            d(36, 4, 3, 16),          # stw at 32
            (62 << 26) | (6 << 21) | (3 << 16) | 24,  # std at 40
            d(14, 7, 0, 4),
            x(23, 8, 3, 7),           # lwzx r8 = [20]
            x(151, 8, 3, 7),          # stwx back
            BLR,
        ]
        self.compare(words, [0] * 16, bytes(memory))

    def test_effective_address_is_32_bit(self):
        # Real code packs a begin/end pointer pair into one
        # register and loads through it; only the low 32 bits
        # form the effective address.
        memory = bytearray(64)
        memory[16:20] = bytes.fromhex("01020304")
        words = [d(32, 4, 3, 0), d(36, 4, 3, 16), BLR]
        gpr = [0] * 16
        gpr[3] = (0x1234 << 32) | 16
        self.compare(words, gpr, bytes(memory))

    def test_rsx_local_memory_window(self):
        # RSX local memory is guest-addressable at 0xC0000000
        # (size 0x0F900000): real boot code stores a byte there
        # right after cellGcmAddressToOffset(local base). The
        # window is separate from the main arena.
        words = [
            d(15, 3, 0, -16384),      # lis r3, 0xC000
            d(14, 4, 0, 0x5A),        # r4 = 0x5A
            d(38, 4, 3, 0),           # stb r4, 0(r3)
            d(34, 5, 3, 0),           # lbz r5, 0(r3)
            d(36, 4, 3, 16),          # stw r4, 16(r3)
            d(32, 6, 3, 16),          # lwz r6, 16(r3)
            BLR,
        ]
        got, tail = run_generated(words, [0] * 16, bytes(64))
        self.assertIn("trapped=0", tail)
        self.assertEqual(int(got["gpr5"]), 0x5A)
        self.assertEqual(int(got["gpr6"]), 0x5A)
        self.assertEqual(got["mem"], bytes(64).hex())
        # Just past the window still traps.
        words = [
            d(15, 3, 0, -16384),      # lis r3, 0xC000
            d(15, 3, 3, 0x0F90),      # r3 += 0x0F900000
            d(34, 5, 3, 0),           # lbz past the window
            BLR,
        ]
        got, tail = run_generated(words, [0] * 16, bytes(64))
        self.assertIn("trapped=1", tail)

    def test_out_of_bounds_and_unknown_trap(self):
        words = [d(14, 3, 0, 60), d(32, 4, 3, 8), BLR]  # lwz at 68 of 64
        self.compare(words, [0] * 16, bytes(64))
        words = [d(14, 3, 0, 7), 0x00000000, d(14, 3, 0, 9), BLR]
        self.compare(words, [0] * 16, bytes(64))

    def test_call_and_return(self):
        words = [
            b_insn(12, lk=1),          # bl +12
            d(14, 4, 3, 1),           # after return
            BLR,
            d(14, 3, 0, 41),          # callee
            BLR,
        ]
        # Reference returns at blr; generated code returns to caller via
        # pc dispatch, so compare only the callee-entry effect by hand.
        got, tail = run_generated(words, [0] * 16, bytes(64))
        self.assertEqual(int(got["gpr3"]), 41)  # callee ran
        self.assertEqual(int(got["gpr4"]), 0)   # blr left the block
        self.assertIn(f"lr={BASE + 4}", tail)


if __name__ == "__main__":
    unittest.main()
