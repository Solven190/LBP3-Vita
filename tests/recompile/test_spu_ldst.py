"""Synthetic SPU quadword load/store form tests.

Generated C++ is compiled with -Werror and compared lane by lane
and byte by byte against the independent Python reference below.
Encodings and semantics are from the public SPU ISA
specification: lqx/stqx add the preferred slots of ra and rb,
lqa/stqa take the sign-extended I16 field with two zero bits
appended as the address, and lqr/stqr add that value to the
instruction address; in every form the low four address bits are
ignored. The bounded local store traps an out-of-range quadword
whole, changing nothing, where hardware would mask the address
with LSLR. No game data.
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


def rr(op, rt, ra, rb):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def lqx(rt, ra, rb):
    return rr(0x1C4, rt, ra, rb)


def stqx(rt, ra, rb):
    return rr(0x144, rt, ra, rb)


def lqa(rt, addr):
    return ri16(0x061, rt, addr // 4)


def stqa(rt, addr):
    return ri16(0x041, rt, addr // 4)


def lqr(rt, disp):
    return ri16(0x067, rt, disp // 4)


def stqr(rt, disp):
    return ri16(0x047, rt, disp // 4)


def reference(words, reg_bits, memory):
    """Execute the load/store forms; (regs, mem, trapped, pc)."""
    reg = [list(lanes) for lanes in reg_bits]
    reg += [[0] * 4 for _ in range(128 - len(reg))]
    mem = bytearray(memory)
    pc = BASE
    steps = 0
    while BASE <= pc < BASE + 4 * len(words) and steps < 1000:
        steps += 1
        ins = decode(words[(pc - BASE) // 4], pc)
        m, o = ins.mnemonic, ins.ops
        if m in ("lqx", "stqx"):
            ea = (reg[o["ra"]][0] + reg[o["rb"]][0]) & MASK
        elif m in ("lqa", "stqa"):
            ea = o["disp"] & MASK
        elif m in ("lqr", "stqr"):
            ea = (pc + o["disp"]) & MASK
        elif m == "bi":
            return reg, bytes(mem), False, reg[o["ra"]][0]
        else:
            raise AssertionError(m)
        ea &= ~15
        if ea + 16 > len(mem):
            return reg, bytes(mem), True, pc
        if m.startswith("l"):
            reg[o["rt"]] = [
                int.from_bytes(mem[ea + 4 * lane:ea + 4 * lane + 4],
                               "big")
                for lane in range(4)]
        else:
            lanes = list(reg[o["rt"]])
            for lane in range(4):
                mem[ea + 4 * lane:ea + 4 * lane + 4] = \
                    lanes[lane].to_bytes(4, "big")
        pc += 4
    return reg, bytes(mem), False, pc


def check(case, words, reg_bits, memory):
    want_reg, want_mem, want_trap, want_pc = reference(
        words, reg_bits, memory)
    result, _ = run_generated(words, reg_bits, memory)
    for i in range(16):
        for j in range(4):
            case.assertEqual(
                int(result[f"r{i}_{j}"], 16), want_reg[i][j],
                f"r{i} lane {j}")
    case.assertEqual(bytes.fromhex(result["mem"]), want_mem)
    case.assertEqual(int(result["trapped"]), 1 if want_trap else 0)
    if want_trap:
        case.assertEqual(int(result["trap_address"], 16), want_pc)


class SpuLoadStoreTests(unittest.TestCase):
    def test_decode_forms(self):
        ins = decode(lqx(3, 4, 5), BASE)
        self.assertEqual((ins.mnemonic, ins.ops),
                         ("lqx", {"rt": 3, "ra": 4, "rb": 5}))
        ins = decode(stqx(3, 4, 5), BASE)
        self.assertEqual((ins.mnemonic, ins.ops),
                         ("stqx", {"rt": 3, "ra": 4, "rb": 5}))
        ins = decode(lqa(3, 64), BASE)
        self.assertEqual((ins.mnemonic, ins.ops),
                         ("lqa", {"rt": 3, "disp": 64}))
        ins = decode(stqa(3, -64), BASE)
        self.assertEqual((ins.mnemonic, ins.ops),
                         ("stqa", {"rt": 3, "disp": -64}))
        ins = decode(lqr(3, -4000), BASE)
        self.assertEqual(ins.mnemonic, "lqr")
        self.assertEqual(ins.ops["disp"], -4000)
        self.assertEqual(ins.ops["target"], BASE - 4000)
        ins = decode(stqr(3, 32), BASE)
        self.assertEqual(ins.mnemonic, "stqr")
        self.assertEqual(ins.ops["target"], BASE + 32)
        # Neighbouring generate-controls forms stay unknown.
        with self.assertRaises(UnknownInstruction):
            decode(rr(0x1D4, 3, 4, 5), BASE)  # cbx
        with self.assertRaises(UnknownInstruction):
            decode(ri16(0x063, 3, 0), BASE)

    def test_execute_forms(self):
        memory = bytes(range(256))
        regs = [[0] * 4 for _ in range(8)]
        regs[1] = [35, 0xDEAD, 0, 0]     # unaligned base
        regs[2] = [21, 0, 0, 0]          # 35 + 21 = 56 -> 48
        regs[3] = [0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00]
        words = [
            lqx(4, 1, 2),                # load at 48
            stqx(3, 1, 2),               # store over 48
            lqx(1, 1, 2),                # aliasing: rt is ra
            lqa(5, 64),
            stqa(3, 80),
            lqr(6, 96 - (BASE + 20)),    # load at 96
            stqr(3, 112 - (BASE + 24)),  # store at 112
            lqa(7, 240),                 # last quadword
            bi(0),
        ]
        check(self, words, regs, memory)

    def test_traps_change_nothing(self):
        memory = bytes(range(256))
        regs = [[0] * 4 for _ in range(8)]
        regs[1] = [256, 0, 0, 0]
        regs[2] = [0, 0, 0, 0]
        regs[3] = [0xA5A5A5A5] * 4
        # x-form one quadword past the end traps.
        check(self, [lqx(4, 1, 2), bi(0)], regs, memory)
        # a-form negative address traps, store writes nothing.
        check(self, [stqa(3, -16), bi(0)], regs, memory)
        # r-form past the end traps.
        check(self, [stqr(3, 256 - BASE), bi(0)], regs, memory)
        # Unaligned sum at the top edge still fits after masking.
        regs[1] = [241, 0, 0, 0]
        regs[2] = [14, 0, 0, 0]          # 255 -> 240
        check(self, [stqx(3, 1, 2), bi(0)], regs, memory)


if __name__ == "__main__":
    unittest.main()
