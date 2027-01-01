"""Synthetic SPU atomic command tests.

A lifted SPU program reserves a 128-byte guest cache line with
GETLLAR, writes it back conditionally with PUTLLC and reads the
outcome from the documented RdAtomicStat channel (27), and
writes unconditionally with PUTLLUC. A conditional write after
the reserved line changed must report failure and write nothing.
Out-of-bounds, misaligned and wrong-size requests refuse by
name with no partial write. No game data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from spu_lift import lift_block  # noqa: E402

BASE = 0x1000
LS_SIZE = 1024
GUEST_SIZE = 4096

# Channel numbers, from the public Cell channel assignment.
LSA = 16
EAH = 17
EAL = 18
SIZE = 19
TAG_ID = 20
CMD = 21
WR_TAG_MASK = 22
WR_TAG_UPDATE = 23
RD_TAG_STAT = 24
RD_ATOMIC_STAT = 27

# MFC command opcodes, from the public Cell documentation.
PUT = 0x20
GETLLAR = 0xD0
PUTLLUC = 0xB0
PUTLLC = 0xB4

LINE = 128
GUEST_LINE = 0x200
LOCAL_LINE = 0x100


def rr(op, rt, ra, rb=0):
    return (op << 21) | (rb << 14) | (ra << 7) | rt


def ri16(op, rt, imm):
    return (op << 23) | ((imm & 0xFFFF) << 7) | rt


def il(rt, imm):
    return ri16(0x081, rt, imm)


def bi(ra):
    return rr(0x1A8, 0, ra)


def rdch(rt, channel):
    return rr(0x00D, rt, channel)


def rchcnt(rt, channel):
    return rr(0x00F, rt, channel)


def wrch(channel, rt):
    return rr(0x10D, rt, channel)


def issue(cmd, lsa=LOCAL_LINE, eal=GUEST_LINE, size=LINE, tag=5):
    """Words writing the command parameters then the command."""
    return [
        il(3, lsa), wrch(LSA, 3),
        il(3, 0), wrch(EAH, 3),
        il(3, eal), wrch(EAL, 3),
        il(3, size), wrch(SIZE, 3),
        il(3, tag), wrch(TAG_ID, 3),
        il(3, cmd), wrch(CMD, 3),
    ]


def wait_tag(tag=5):
    return [
        il(3, 1 << tag), wrch(WR_TAG_MASK, 3),
        il(3, 2), wrch(WR_TAG_UPDATE, 3),
        rdch(9, RD_TAG_STAT),
    ]


def run_generated(words, setup=""):
    """Run lifted words; print registers, trap and both memories.

    The guest line at GUEST_LINE starts as bytes 0..127 and the
    local line at LOCAL_LINE as 128..255, so a transfer either
    way is visible byte for byte. Setup C++ runs before the call
    and may reseat either pattern.
    """
    source = lift_block(words, BASE, "lifted")
    main = f"""
#include <cstdint>
#include <cstdio>
#include "guest/guest_memory.hpp"
#include "spu/spu_dma.hpp"
#include "spu/spu_state.hpp"
namespace lbp3::spu {{
void lifted(SpuState&, LocalStore&, SpuMfc* = nullptr);
}}
int main() {{
    lbp3::LocalStore store({LS_SIZE});
    lbp3::GuestMemory guest({GUEST_SIZE});
    lbp3::SpuMfc mfc(store, guest);
    for (int i = 0; i < {LINE}; ++i) {{
        guest.data({GUEST_LINE})[i] = (std::uint8_t)i;
        store.data({LOCAL_LINE})[i] = (std::uint8_t)(128 + i);
    }}
    {setup}
    lbp3::SpuState s;
    s.reg[0][0] = {BASE + 4 * len(words)};
    lbp3::spu::lifted(s, store, &mfc);
    for (int i = 3; i < 16; ++i)
        std::printf("r%d=%u\\n", i, s.reg[i][0]);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("trap_reason=%s\\n", s.trap_reason);
    std::printf("error_name=%s\\n",
                lbp3::spu_dma_error_name(mfc.last_error()));
    std::printf("error_channel=%u\\n", mfc.last_error_channel());
    std::printf("count_atomic=%u\\n",
                mfc.channel_count({RD_ATOMIC_STAT}));
    std::printf("guest_line=");
    for (int i = 0; i < {LINE}; ++i)
        std::printf("%u,", guest.data({GUEST_LINE})[i]);
    std::printf("\\nlocal_line=");
    for (int i = 0; i < {LINE}; ++i)
        std::printf("%u,", store.data({LOCAL_LINE})[i]);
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
             os.path.join(engine, "spu", "spu_dma.cpp"),
             "-o", exe],
            check=True, capture_output=True, text=True)
        out = subprocess.run([exe], check=True, capture_output=True,
                             text=True).stdout
    result = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        result[key] = value
    return result


def line_bytes(result, key):
    return [int(v) for v in result[key].rstrip(",").split(",")]


class SpuAtomicTests(unittest.TestCase):
    def test_reserve_and_conditional_write_success(self):
        words = (
            issue(GETLLAR)
            + [rchcnt(10, RD_ATOMIC_STAT), rdch(11, RD_ATOMIC_STAT)]
            + wait_tag()
            # Write back from the second local line (zeroed), so
            # the guest change is visible byte for byte; the
            # reservation is on the guest line, not on which
            # local line supplies the data.
            + issue(PUTLLC, lsa=LOCAL_LINE + LINE)
            + [rchcnt(12, RD_ATOMIC_STAT), rdch(13, RD_ATOMIC_STAT)]
            + wait_tag()
            + [bi(0)]
        )
        got = run_generated(words)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r9"]), 1 << 5)  # tag completed
        self.assertEqual(int(got["r10"]), 1)  # status waiting
        self.assertEqual(int(got["r11"]), 0)  # reserve status ok
        self.assertEqual(int(got["r12"]), 1)
        self.assertEqual(int(got["r13"]), 0)  # write succeeded
        self.assertEqual(int(got["count_atomic"]), 0)
        # GETLLAR brought the guest line into local store exactly,
        # and PUTLLC wrote the zeroed second local line over it.
        self.assertEqual(line_bytes(got, "local_line"),
                         list(range(LINE)))
        self.assertEqual(line_bytes(got, "guest_line"),
                         [0] * LINE)

    def test_conditional_write_after_change_fails(self):
        # Reserve, then an ordinary PUT changes the reserved
        # guest line; the conditional write must then fail by
        # status and write nothing over the change.
        words = (
            issue(GETLLAR)
            + [rdch(11, RD_ATOMIC_STAT)]
            + issue(PUT, lsa=LOCAL_LINE + LINE, size=LINE)
            + wait_tag()
            + issue(PUTLLC)
            + [rdch(13, RD_ATOMIC_STAT)]
            + wait_tag()
            + [bi(0)]
        )
        got = run_generated(words)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r11"]), 0)
        self.assertEqual(int(got["r13"]), 1)  # failure status
        # The guest line keeps exactly what the intervening PUT
        # wrote (the zeroed second local line); the failed
        # conditional write put nothing over it.
        self.assertEqual(line_bytes(got, "guest_line"),
                         [0] * LINE)

    def test_unconditional_write_and_no_reservation(self):
        # PUTLLUC writes the local pattern over the guest line
        # with no reservation at all.
        words = (issue(PUTLLUC)
                 + [rdch(13, RD_ATOMIC_STAT)]
                 + wait_tag()
                 + [bi(0)])
        got = run_generated(words)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r13"]), 0)
        self.assertEqual(line_bytes(got, "guest_line"),
                         list(range(128, 128 + LINE)))
        # PUTLLC with no reservation fails by status, writes
        # nothing, and is not a trap.
        words = (issue(PUTLLC)
                 + [rdch(13, RD_ATOMIC_STAT)]
                 + wait_tag()
                 + [bi(0)])
        got = run_generated(words)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r13"]), 1)
        self.assertEqual(line_bytes(got, "guest_line"),
                         list(range(LINE)))

    def test_bounds_alignment_size_refused_by_name(self):
        cases = [
            # Guest line past the arena end.
            (issue(GETLLAR, eal=GUEST_SIZE), "dma_out_of_bounds"),
            # Local line past the store end.
            (issue(GETLLAR, lsa=LS_SIZE), "dma_out_of_bounds"),
            # 128-byte line must be 128-byte aligned both sides.
            (issue(GETLLAR, eal=GUEST_LINE + 16), "dma_alignment"),
            (issue(PUTLLC, lsa=LOCAL_LINE + 16), "dma_alignment"),
            # Atomic transfers are exactly one 128-byte line.
            (issue(GETLLAR, size=64), "dma_size"),
            (issue(PUTLLUC, size=256), "dma_size"),
        ]
        for words, reason in cases:
            got = run_generated(words + [bi(0)])
            self.assertEqual(got["trapped"], "1", got)
            self.assertEqual(got["trap_reason"], reason, got)
            self.assertEqual(line_bytes(got, "guest_line"),
                             list(range(LINE)))
            self.assertEqual(line_bytes(got, "local_line"),
                             list(range(128, 128 + LINE)))
        # Reading atomic status with none pending would block on
        # hardware; here it is a named trap.
        got = run_generated([rdch(3, RD_ATOMIC_STAT), bi(0)])
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "atomic_stat_not_ready")
        self.assertEqual(int(got["error_channel"]), RD_ATOMIC_STAT)
        # Writing the read-only status channel is a direction
        # error, as with the other read channels.
        got = run_generated(
            [il(3, 1), wrch(RD_ATOMIC_STAT, 3), bi(0)])
        self.assertEqual(got["trap_reason"], "channel_direction")


if __name__ == "__main__":
    unittest.main()
