"""Synthetic SPU mailbox and signal-notification tests.

A lifted SPU program exchanges 32-bit messages with the host
through the documented mailbox channels (outbound 28, inbound
29, outbound interrupt 30) and reads the two signal notification
registers (channels 3 and 4) in overwrite and logical-OR mode.
Reading an empty mailbox or signal, writing a full mailbox, and
unsupported or wrong-direction channels must refuse by name with
no invented state. No game data.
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
RD_SIG_NOTIFY1 = 3
RD_SIG_NOTIFY2 = 4
WR_OUT_MBOX = 28
RD_IN_MBOX = 29
WR_OUT_INTR_MBOX = 30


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
    """Run lifted words with host-side setup C++ before the call.

    After the call the harness drains the outbound mailboxes from
    the host side and prints registers, trap, counts and the
    drained values (or -1 when a mailbox holds nothing).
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
    auto out = mfc.host_read_out_mbox();
    auto intr = mfc.host_read_out_intr_mbox();
    std::printf("host_out=%lld\\n",
                out ? (long long)*out : -1LL);
    std::printf("host_intr=%lld\\n",
                intr ? (long long)*intr : -1LL);
    std::printf("count_out=%u\\n",
                mfc.channel_count({WR_OUT_MBOX}));
    std::printf("count_in=%u\\n", mfc.channel_count({RD_IN_MBOX}));
    std::printf("count_intr=%u\\n",
                mfc.channel_count({WR_OUT_INTR_MBOX}));
    std::printf("count_sig1=%u\\n",
                mfc.channel_count({RD_SIG_NOTIFY1}));
    std::printf("count_sig2=%u\\n",
                mfc.channel_count({RD_SIG_NOTIFY2}));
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


class SpuMailboxTests(unittest.TestCase):
    def test_message_round_trip_and_counts(self):
        setup = """
            mfc.host_write_in_mbox(0x111);
            mfc.host_write_in_mbox(0x222);
        """
        words = [
            rchcnt(10, RD_IN_MBOX),      # two waiting
            rchcnt(11, WR_OUT_MBOX),     # one slot free
            rdch(12, RD_IN_MBOX),
            wrch(WR_OUT_MBOX, 12),       # echo first to host
            rdch(13, RD_IN_MBOX),
            wrch(WR_OUT_INTR_MBOX, 13),  # second via interrupt box
            rchcnt(14, RD_IN_MBOX),
            rchcnt(15, WR_OUT_MBOX),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), 2)
        self.assertEqual(int(got["r11"]), 1)
        self.assertEqual(int(got["r12"]), 0x111)
        self.assertEqual(int(got["r13"]), 0x222)
        self.assertEqual(int(got["r14"]), 0)
        self.assertEqual(int(got["r15"]), 0)
        self.assertEqual(int(got["host_out"]), 0x111)
        self.assertEqual(int(got["host_intr"]), 0x222)
        # Drained by the host, both outbound slots are free again.
        self.assertEqual(int(got["count_out"]), 1)
        self.assertEqual(int(got["count_intr"]), 1)
        self.assertEqual(int(got["count_in"]), 0)

    def test_full_and_empty_refused_by_name(self):
        # Second outbound write: capacity one, first is preserved.
        got = run_generated(
            [il(3, 0x77), wrch(WR_OUT_MBOX, 3),
             il(3, 0x88), wrch(WR_OUT_MBOX, 3), bi(0)])
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "mailbox_full")
        self.assertEqual(int(got["error_channel"]), WR_OUT_MBOX)
        self.assertEqual(int(got["host_out"]), 0x77)
        # Interrupt mailbox likewise.
        got = run_generated(
            [il(3, 1), wrch(WR_OUT_INTR_MBOX, 3),
             il(3, 2), wrch(WR_OUT_INTR_MBOX, 3), bi(0)])
        self.assertEqual(got["trap_reason"], "mailbox_full")
        self.assertEqual(int(got["host_intr"]), 1)
        # Reading an empty inbound mailbox would block on
        # hardware; here it is a named trap, never a guess.
        got = run_generated([rdch(3, RD_IN_MBOX), bi(0)])
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "mailbox_empty")
        self.assertEqual(int(got["error_channel"]), RD_IN_MBOX)
        # Host side: the inbound queue holds four; a fifth write
        # is refused by name and the queued four survive in order.
        setup = """
            bool ok = mfc.host_write_in_mbox(10);
            ok = mfc.host_write_in_mbox(20) && ok;
            ok = mfc.host_write_in_mbox(30) && ok;
            ok = mfc.host_write_in_mbox(40) && ok;
            bool fifth = mfc.host_write_in_mbox(50);
            std::printf("setup_ok=%d\\n", ok ? 1 : 0);
            std::printf("fifth=%d\\n", fifth ? 1 : 0);
            std::printf("setup_error=%s\\n",
                        lbp3::spu_dma_error_name(mfc.last_error()));
        """
        words = [rdch(10, RD_IN_MBOX), rdch(11, RD_IN_MBOX),
                 rdch(12, RD_IN_MBOX), rdch(13, RD_IN_MBOX),
                 rchcnt(14, RD_IN_MBOX), bi(0)]
        got = run_generated(words, setup)
        self.assertEqual(got["setup_ok"], "1", got)
        self.assertEqual(got["fifth"], "0", got)
        self.assertEqual(got["setup_error"], "mailbox_full")
        self.assertEqual([int(got[f"r{i}"]) for i in range(10, 14)],
                         [10, 20, 30, 40])
        self.assertEqual(int(got["r14"]), 0)

    def test_signal_overwrite_and_or_modes(self):
        setup = """
            // Signal 1 defaults to overwrite: last write wins.
            mfc.host_write_signal(3, 0xF0);
            mfc.host_write_signal(3, 0x0F);
            // Signal 2 in logical-OR mode accumulates bits.
            mfc.host_set_signal_mode(
                4, lbp3::SpuMfc::SignalMode::LogicalOr);
            mfc.host_write_signal(4, 0xF0);
            mfc.host_write_signal(4, 0x0F);
        """
        words = [
            rchcnt(10, RD_SIG_NOTIFY1),
            rchcnt(11, RD_SIG_NOTIFY2),
            rdch(12, RD_SIG_NOTIFY1),
            rdch(13, RD_SIG_NOTIFY2),
            rchcnt(14, RD_SIG_NOTIFY1),
            rchcnt(15, RD_SIG_NOTIFY2),
            bi(0),
        ]
        got = run_generated(words, setup)
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), 1)
        self.assertEqual(int(got["r11"]), 1)
        self.assertEqual(int(got["r12"]), 0x0F)
        self.assertEqual(int(got["r13"]), 0xFF)
        # Reading clears the register: counts fall to zero.
        self.assertEqual(int(got["r14"]), 0)
        self.assertEqual(int(got["r15"]), 0)
        # A written zero is still a pending signal.
        got = run_generated(
            [rchcnt(10, RD_SIG_NOTIFY1), rdch(11, RD_SIG_NOTIFY1),
             bi(0)],
            "mfc.host_write_signal(3, 0);")
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), 1)
        self.assertEqual(int(got["r11"]), 0)
        # Reading with nothing pending would block on hardware;
        # here it is a named trap.
        got = run_generated([rdch(3, RD_SIG_NOTIFY2), bi(0)])
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "signal_empty")
        self.assertEqual(int(got["error_channel"]), RD_SIG_NOTIFY2)

    def test_direction_and_unsupported_named(self):
        # Writing a read-only channel and reading a write-only one.
        got = run_generated([il(3, 1), wrch(RD_IN_MBOX, 3), bi(0)])
        self.assertEqual(got["trap_reason"], "channel_direction")
        got = run_generated([rdch(3, WR_OUT_MBOX), bi(0)])
        self.assertEqual(got["trap_reason"], "channel_direction")
        got = run_generated([il(3, 1), wrch(RD_SIG_NOTIFY1, 3),
                             bi(0)])
        self.assertEqual(got["trap_reason"], "channel_direction")
        # Unsupported channel stays named, from either side.
        got = run_generated([il(3, 1), wrch(99, 3), bi(0)])
        self.assertEqual(got["trap_reason"], "channel_unsupported")
        self.assertEqual(int(got["error_channel"]), 99)
        setup = """
            bool bad = mfc.host_write_signal(99, 1);
            std::printf("bad_signal=%d\\n", bad ? 1 : 0);
            std::printf("bad_error=%s\\n",
                        lbp3::spu_dma_error_name(mfc.last_error()));
            bool bad_mode = mfc.host_set_signal_mode(
                99, lbp3::SpuMfc::SignalMode::LogicalOr);
            std::printf("bad_mode=%d\\n", bad_mode ? 1 : 0);
        """
        got = run_generated([bi(0)], setup)
        self.assertEqual(got["bad_signal"], "0", got)
        self.assertEqual(got["bad_error"], "channel_unsupported")
        self.assertEqual(got["bad_mode"], "0", got)


if __name__ == "__main__":
    unittest.main()
