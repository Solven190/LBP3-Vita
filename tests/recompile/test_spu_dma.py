"""Synthetic SPU channel and MFC DMA tests.

A lifted SPU program drives the runtime MFC model
(engine/spu/spu_dma.hpp) through wrch/rdch/rchcnt: DMA GET from
bounded guest memory into the bounded local store, tag-group
completion wait, DMA PUT back, and a small naturally aligned
transfer. Every refused request (out of bounds, alignment,
unsupported size, unsupported channel or command) must trap by
name and change no byte on either side. No game data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

from spu_decode import decode  # noqa: E402
from spu_lift import lift_block  # noqa: E402

BASE = 0x1000
LS_SIZE = 1024
GUEST_SIZE = 4096

# MFC channel numbers, from the public Cell channel assignment.
MFC_RD_TAG_MASK = 12
MFC_LSA = 16
MFC_EAH = 17
MFC_EAL = 18
MFC_SIZE = 19
MFC_TAG_ID = 20
MFC_CMD = 21
MFC_WR_TAG_MASK = 22
MFC_WR_TAG_UPDATE = 23
MFC_RD_TAG_STAT = 24

MFC_PUT_CMD = 0x20
MFC_GET_CMD = 0x40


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


def dma_words(lsa, eal, size, tag, cmd, stat_reg, eah=0,
              update=2):
    """Issue one DMA command and wait for its tag group."""
    return [
        il(3, lsa), wrch(MFC_LSA, 3),
        il(3, eah), wrch(MFC_EAH, 3),
        il(3, eal), wrch(MFC_EAL, 3),
        il(3, size), wrch(MFC_SIZE, 3),
        il(3, tag), wrch(MFC_TAG_ID, 3),
        il(3, cmd), wrch(MFC_CMD, 3),
        il(3, 1 << tag), wrch(MFC_WR_TAG_MASK, 3),
        il(3, update), wrch(MFC_WR_TAG_UPDATE, 3),
        rdch(stat_reg, MFC_RD_TAG_STAT),
    ]


def run_generated(words, guest, local=None, bind_mfc=True):
    source = lift_block(words, BASE, "lifted")
    local = bytes(LS_SIZE) if local is None else local
    guest_init = ", ".join(str(b) for b in guest)
    local_init = ", ".join(str(b) for b in local)
    # The lifted signature carries the MFC explicitly, or null
    # when the harness binds none.
    call = "lbp3::spu::lifted(s, store, &mfc);" if bind_mfc else \
        "lbp3::spu::lifted(s, store);"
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
    unsigned char local_bytes[] = {{{local_init}}};
    for (std::size_t i = 0; i < {LS_SIZE}; ++i)
        store.data(0)[i] = local_bytes[i];
    lbp3::GuestMemory guest({GUEST_SIZE});
    unsigned char guest_bytes[] = {{{guest_init}}};
    for (std::size_t i = 0; i < {GUEST_SIZE}; ++i)
        guest.data(0)[i] = guest_bytes[i];
    lbp3::SpuMfc mfc(store, guest);
    lbp3::SpuState s;
    s.reg[0][0] = {BASE + 4 * len(words)};
    {call}
    for (int i = 3; i < 16; ++i)
        std::printf("r%d=%u\\n", i, s.reg[i][0]);
    std::printf("pc=%u\\n", s.pc);
    std::printf("trapped=%d\\n", s.trapped ? 1 : 0);
    std::printf("trap_address=%u\\n", s.trap_address);
    std::printf("trap_reason=%s\\n", s.trap_reason);
    std::printf("error_channel=%u\\n", mfc.last_error_channel());
    std::printf("error_element=%d\\n", mfc.last_error_element());
    std::printf("local=");
    for (std::size_t i = 0; i < {LS_SIZE}; ++i)
        std::printf("%02x", store.data(0)[i]);
    std::printf("\\nguest=");
    for (std::size_t i = 0; i < {GUEST_SIZE}; ++i)
        std::printf("%02x", guest.data(0)[i]);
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


class SpuDmaTests(unittest.TestCase):
    def test_channel_instruction_decode(self):
        self.assertEqual(decode(rdch(3, MFC_RD_TAG_STAT), BASE).mnemonic,
                         "rdch")
        self.assertEqual(decode(rdch(3, MFC_RD_TAG_STAT), BASE).ops,
                         {"rt": 3, "channel": MFC_RD_TAG_STAT})
        self.assertEqual(decode(wrch(MFC_CMD, 4), BASE).mnemonic, "wrch")
        self.assertEqual(decode(wrch(MFC_CMD, 4), BASE).ops,
                         {"rt": 4, "channel": MFC_CMD})
        self.assertEqual(decode(rchcnt(5, MFC_CMD), BASE).mnemonic,
                         "rchcnt")
        self.assertEqual(decode(rchcnt(5, MFC_CMD), BASE).ops,
                         {"rt": 5, "channel": MFC_CMD})

    def test_get_wait_put_round_trip_byte_exact(self):
        guest = bytearray(GUEST_SIZE)
        pattern = bytes((i * 7 + 3) & 0xFF for i in range(32))
        guest[0x200:0x220] = pattern
        guest[0x404:0x408] = b"\xde\xad\xbe\xef"
        words = (
            # GET 32 bytes guest 0x200 -> local 0x100, tag 3.
            dma_words(0x100, 0x200, 32, 3, MFC_GET_CMD, 10)
            # PUT the same bytes local 0x100 -> guest 0x300, tag 4.
            + dma_words(0x100, 0x300, 32, 4, MFC_PUT_CMD, 11)
            # Small 4-byte GET, naturally aligned, same low bits.
            + dma_words(0x204, 0x404, 4, 5, MFC_GET_CMD, 12)
            + [rchcnt(13, MFC_CMD),
               rdch(14, MFC_RD_TAG_MASK),
               bi(0)]
        )
        got = run_generated(words, bytes(guest))
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["pc"]), BASE + 4 * len(words))
        # Tag status reports exactly the waited group each time.
        self.assertEqual(int(got["r10"]), 1 << 3)
        self.assertEqual(int(got["r11"]), 1 << 4)
        self.assertEqual(int(got["r12"]), 1 << 5)
        # Non-blocking command channel count is one; the tag mask
        # read back is the last mask written.
        self.assertEqual(int(got["r13"]), 1)
        self.assertEqual(int(got["r14"]), 1 << 5)
        local = bytes.fromhex(got["local"])
        guest_after = bytes.fromhex(got["guest"])
        self.assertEqual(local[0x100:0x120], pattern)
        self.assertEqual(guest_after[0x300:0x320], pattern)
        self.assertEqual(local[0x204:0x208], b"\xde\xad\xbe\xef")
        # Nothing else moved on either side.
        want_local = bytearray(LS_SIZE)
        want_local[0x100:0x120] = pattern
        want_local[0x204:0x208] = b"\xde\xad\xbe\xef"
        self.assertEqual(local, bytes(want_local))
        want_guest = bytearray(guest)
        want_guest[0x300:0x320] = pattern
        self.assertEqual(guest_after, bytes(want_guest))

    def assert_refused(self, words, guest, reason, local=None):
        got = run_generated(words, guest, local)
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], reason, got)
        # No partial write on either side.
        self.assertEqual(bytes.fromhex(got["guest"]), guest)
        self.assertEqual(bytes.fromhex(got["local"]),
                         bytes(LS_SIZE) if local is None else local)
        return got

    def test_out_of_bounds_refused_without_partial(self):
        guest = bytes((i & 0xFF) for i in range(GUEST_SIZE))
        # Guest side runs past the arena.
        self.assert_refused(
            dma_words(0x100, GUEST_SIZE - 16, 32, 1, MFC_GET_CMD, 10)
            + [bi(0)], guest, "dma_out_of_bounds")
        # Local side runs past the store.
        self.assert_refused(
            dma_words(LS_SIZE - 16, 0x200, 32, 1, MFC_GET_CMD, 10)
            + [bi(0)], guest, "dma_out_of_bounds")
        # A nonzero effective-address high half is outside the arena.
        self.assert_refused(
            dma_words(0x100, 0x200, 32, 1, MFC_GET_CMD, 10, eah=1)
            + [bi(0)], guest, "dma_out_of_bounds")

    def test_alignment_and_size_refused_without_partial(self):
        guest = bytes(GUEST_SIZE)
        # 32-byte transfer, local address not 16-aligned.
        self.assert_refused(
            dma_words(0x104, 0x200, 32, 1, MFC_GET_CMD, 10) + [bi(0)],
            guest, "dma_alignment")
        # 4-byte transfer whose low address bits differ.
        self.assert_refused(
            dma_words(0x200, 0x404, 4, 1, MFC_GET_CMD, 10) + [bi(0)],
            guest, "dma_alignment")
        # Sizes outside 1/2/4/8 and multiples of 16 up to 16 KB.
        for size in (0, 3, 24, 16384 + 16):
            self.assert_refused(
                dma_words(0x100, 0x200, size, 1, MFC_GET_CMD, 10)
                + [bi(0)], guest, "dma_size")

    def test_unsupported_channel_and_command_named(self):
        guest = bytes(GUEST_SIZE)
        # Writing a channel the model does not implement.
        got = self.assert_refused(
            [il(3, 1), wrch(99, 3), bi(0)], guest,
            "channel_unsupported")
        self.assertEqual(int(got["error_channel"]), 99)
        # Reading a write-only command channel.
        self.assert_refused(
            [rdch(3, MFC_LSA), bi(0)], guest, "channel_direction")
        # The quadword atomic variant is not modelled yet.
        self.assert_refused(
            dma_words(0x100, 0x200, 32, 1, 0xB8, 10) + [bi(0)],
            guest, "dma_cmd_unsupported")
        # Tag identifier outside the documented 0..31.
        self.assert_refused(
            dma_words(0x100, 0x200, 32, 32, MFC_GET_CMD, 10) + [bi(0)],
            guest, "dma_tag")

    def test_tag_status_without_update_and_unbound_mfc(self):
        guest = bytes(GUEST_SIZE)
        # Reading tag status with no update requested would block
        # on hardware; here it is a named trap, never a guess.
        self.assert_refused([rdch(3, MFC_RD_TAG_STAT), bi(0)], guest,
                            "tag_stat_not_ready")
        # Channel access with no MFC bound traps by name too.
        got = run_generated([il(3, 1), wrch(MFC_LSA, 3), bi(0)],
                            guest, bind_mfc=False)
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], "channel_unavailable")


if __name__ == "__main__":
    unittest.main()
