"""Synthetic SPU event-channel tests.

A lifted SPU program synchronises on events from several
modelled sources through the documented event channels:
RdEventStat (0), WrEventMask (1), WrEventAck (2) and
RdEventMask (11). Supported bits are those whose sources this
model has: tag status update, inbound mailbox written, PU
mailbox / interrupt-mailbox available, signal 1/2 and lock-line
reservation lost. Masked events are not reported until unmasked,
acknowledging clears only the acknowledged bits, and an
unsupported bit, a wrong-direction access or reading status with
nothing masked pending refuses by name with state unchanged.
No game data.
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

RD_EVENT_STAT = 0
WR_EVENT_MASK = 1
WR_EVENT_ACK = 2
RD_EVENT_MASK = 11

EV_TAG = 0x001
EV_MBOX = 0x010
EV_PU_INTR = 0x040
EV_PU_MBOX = 0x080
EV_SIGNAL2 = 0x100
EV_SIGNAL1 = 0x200
EV_LLR_LOST = 0x400
EV_DECREMENTER = 0x020  # documented, source not modelled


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


def run_generated(words, setup=""):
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
    std::printf("error_value=%u\\n", mfc.last_error_value());
    auto mask = mfc.read_channel({RD_EVENT_MASK});
    std::printf("host_mask=%lld\\n",
                mask ? (long long)*mask : -1LL);
    std::printf("count_stat=%u\\n",
                mfc.channel_count({RD_EVENT_STAT}));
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


class SpuEventTests(unittest.TestCase):
    def test_mask_stat_ack_round_trip(self):
        setup = f"""
            bool ok = mfc.host_raise_event({EV_SIGNAL1 | EV_MBOX});
            std::printf("raise_ok=%d\\n", ok ? 1 : 0);
        """
        words = [
            il(3, EV_SIGNAL1 | EV_MBOX),
            wrch(WR_EVENT_MASK, 3),
            rdch(10, RD_EVENT_MASK),
            rchcnt(11, RD_EVENT_STAT),
            rdch(12, RD_EVENT_STAT),
            il(3, EV_SIGNAL1),
            wrch(WR_EVENT_ACK, 3),
            rdch(13, RD_EVENT_STAT),
            il(3, EV_MBOX),
            wrch(WR_EVENT_ACK, 3),
            rchcnt(14, RD_EVENT_STAT),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(got["raise_ok"], "1", got)
        self.assertEqual(int(got["r10"]), EV_SIGNAL1 | EV_MBOX)
        self.assertEqual(int(got["r11"]), 1)
        # Status reports both, reading it clears neither.
        self.assertEqual(int(got["r12"]), EV_SIGNAL1 | EV_MBOX)
        self.assertEqual(int(got["r13"]), EV_MBOX)
        self.assertEqual(int(got["r14"]), 0)
        self.assertEqual(int(got["count_stat"]), 0)
        # Modelled sources raise their own events: an inbound
        # mailbox write and a signal write.
        setup = """
            mfc.host_write_in_mbox(0x123);
            mfc.host_write_signal(4, 0x55);
        """
        words = [
            il(3, EV_MBOX | EV_SIGNAL2),
            wrch(WR_EVENT_MASK, 3),
            rdch(10, RD_EVENT_STAT),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), EV_MBOX | EV_SIGNAL2)

    def test_masked_event_not_reported_until_unmasked(self):
        setup = f"mfc.host_raise_event({EV_SIGNAL1});"
        words = [
            il(3, EV_MBOX),               # signal masked out
            wrch(WR_EVENT_MASK, 3),
            rchcnt(10, RD_EVENT_STAT),
            il(3, EV_SIGNAL1),            # now unmasked
            wrch(WR_EVENT_MASK, 3),
            rchcnt(11, RD_EVENT_STAT),
            rdch(12, RD_EVENT_STAT),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), 0)
        self.assertEqual(int(got["r11"]), 1)
        self.assertEqual(int(got["r12"]), EV_SIGNAL1)
        # Reading status with nothing masked pending would block
        # on hardware; here it is a named trap.
        got = run_generated([rdch(3, RD_EVENT_STAT), bi(0)])
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "event_stat_not_ready")
        self.assertEqual(int(got["error_channel"]), RD_EVENT_STAT)

    def test_ack_clears_only_acknowledged_bits(self):
        setup = f"""
            mfc.host_raise_event(
                {EV_TAG | EV_PU_MBOX | EV_LLR_LOST});
        """
        words = [
            il(3, EV_TAG | EV_PU_MBOX | EV_LLR_LOST | EV_PU_INTR),
            wrch(WR_EVENT_MASK, 3),
            il(3, EV_PU_MBOX),
            wrch(WR_EVENT_ACK, 3),
            rdch(10, RD_EVENT_STAT),
            # Acknowledging a supported bit that is not pending
            # is harmless and clears nothing else.
            il(3, EV_PU_INTR),
            wrch(WR_EVENT_ACK, 3),
            rdch(11, RD_EVENT_STAT),
            il(3, EV_TAG | EV_LLR_LOST),
            wrch(WR_EVENT_ACK, 3),
            rchcnt(12, RD_EVENT_STAT),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), EV_TAG | EV_LLR_LOST)
        self.assertEqual(int(got["r11"]), EV_TAG | EV_LLR_LOST)
        self.assertEqual(int(got["r12"]), 0)

    def test_unsupported_bit_and_direction_named(self):
        # Masking an unmodelled documented bit refuses by name
        # and leaves the previous mask standing.
        setup = f"mfc.host_raise_event({EV_SIGNAL1});"
        words = [
            il(3, EV_SIGNAL1),
            wrch(WR_EVENT_MASK, 3),
            il(3, EV_SIGNAL1 | EV_DECREMENTER),
            wrch(WR_EVENT_MASK, 3),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "event_unsupported")
        self.assertEqual(int(got["error_channel"]), WR_EVENT_MASK)
        self.assertEqual(int(got["host_mask"]), EV_SIGNAL1)
        self.assertEqual(int(got["count_stat"]), 1)
        # Acknowledging an unsupported bit likewise clears
        # nothing.
        words = [
            il(3, EV_SIGNAL1),
            wrch(WR_EVENT_MASK, 3),
            il(3, EV_SIGNAL1 | 0x800),
            wrch(WR_EVENT_ACK, 3),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trap_reason"], "event_unsupported")
        self.assertEqual(int(got["error_channel"]), WR_EVENT_ACK)
        self.assertEqual(int(got["count_stat"]), 1)
        # Host injection of a mix with an unsupported bit sets
        # none of it.
        setup = f"""
            bool ok = mfc.host_raise_event(
                {EV_SIGNAL1 | EV_DECREMENTER});
            std::printf("raise_ok=%d\\n", ok ? 1 : 0);
            std::printf("raise_error=%s\\n",
                        lbp3::spu_dma_error_name(mfc.last_error()));
        """
        words = [
            il(3, EV_SIGNAL1),
            wrch(WR_EVENT_MASK, 3),
            rchcnt(10, RD_EVENT_STAT),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(got["raise_ok"], "0", got)
        self.assertEqual(got["raise_error"], "event_unsupported")
        self.assertEqual(int(got["r10"]), 0)
        # Wrong direction on every event channel, and an
        # unsupported channel, stay named.
        for words in (
            [il(3, 1), wrch(RD_EVENT_STAT, 3), bi(0)],
            [rdch(3, WR_EVENT_MASK), bi(0)],
            [rdch(3, WR_EVENT_ACK), bi(0)],
            [il(3, 1), wrch(RD_EVENT_MASK, 3), bi(0)],
        ):
            got = run_generated(words)
            self.assertEqual(got["trap_reason"],
                             "channel_direction", got)
        got = run_generated([il(3, 1), wrch(99, 3), bi(0)])
        self.assertEqual(got["trap_reason"], "channel_unsupported")
        self.assertEqual(int(got["error_channel"]), 99)


if __name__ == "__main__":
    unittest.main()
