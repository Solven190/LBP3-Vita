"""Synthetic SPU list DMA tests.

A lifted SPU program drives the runtime MFC model through
GETL/PUTL list commands: list elements (transfer size and
effective-address low half, big-endian) live in the local store,
the data buffer starts at the LSA channel value, the list itself
is addressed by the EAL channel value, the Size channel carries
the list size in bytes, and each element's local segment is
16-byte aligned. The whole list is validated before a byte
moves, so a bad element anywhere refuses the command by name,
with its element index, and transfers nothing. No game data.
"""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from test_spu_dma import (  # noqa: E402
    GUEST_SIZE, LS_SIZE, MFC_CMD, MFC_EAH, MFC_EAL, MFC_LSA,
    MFC_RD_TAG_STAT, MFC_SIZE, MFC_TAG_ID, MFC_WR_TAG_MASK,
    MFC_WR_TAG_UPDATE, bi, il, rdch, run_generated, wrch,
)

MFC_PUTL_CMD = 0x24
MFC_PUTLF_CMD = 0x26
MFC_GETL_CMD = 0x44
MFC_GETLB_CMD = 0x45

LIST_AT = 0x80
DATA_AT = 0x100
STALL = 1 << 31


def list_bytes(elements):
    """Elements are (size, ea_low) or (size, ea_low, flags)."""
    out = bytearray()
    for element in elements:
        size, ea_low = element[0], element[1]
        flags = element[2] if len(element) > 2 else 0
        out += struct.pack(">II", flags | size, ea_low)
    return bytes(out)


def local_with_list(elements, at=LIST_AT):
    local = bytearray(LS_SIZE)
    blob = list_bytes(elements)
    local[at:at + len(blob)] = blob
    return bytes(local)


def list_words(data_at, list_at, list_size, tag, cmd, stat_reg,
               eah=0):
    """Issue one list DMA command and wait for its tag group."""
    return [
        il(3, data_at), wrch(MFC_LSA, 3),
        il(3, eah), wrch(MFC_EAH, 3),
        il(3, list_at), wrch(MFC_EAL, 3),
        il(3, list_size), wrch(MFC_SIZE, 3),
        il(3, tag), wrch(MFC_TAG_ID, 3),
        il(3, cmd), wrch(MFC_CMD, 3),
        il(3, 1 << tag), wrch(MFC_WR_TAG_MASK, 3),
        il(3, 2), wrch(MFC_WR_TAG_UPDATE, 3),
        rdch(stat_reg, MFC_RD_TAG_STAT),
    ]


class SpuListDmaTests(unittest.TestCase):
    def assert_refused(self, words, guest, local, reason, element):
        got = run_generated(words, guest, local)
        self.assertEqual(got["trapped"], "1", got)
        self.assertEqual(got["trap_reason"], reason, got)
        self.assertEqual(int(got["error_element"]), element, got)
        # The whole list was validated first: nothing moved.
        self.assertEqual(bytes.fromhex(got["guest"]), guest)
        self.assertEqual(bytes.fromhex(got["local"]), local)
        return got

    def test_getl_putl_round_trip_byte_exact(self):
        guest = bytearray(GUEST_SIZE)
        big = bytes((i * 5 + 1) & 0xFF for i in range(32))
        tail = bytes((i * 3 + 9) & 0xFF for i in range(16))
        guest[0x200:0x220] = big
        guest[0x404:0x408] = b"\xde\xad\xbe\xef"
        guest[0x500:0x510] = tail
        get_list = [(32, 0x200), (4, 0x404), (16, 0x500)]
        put_list = [(32, 0x600), (4, 0x704), (16, 0x800)]
        local = bytearray(local_with_list(get_list))
        blob = list_bytes(put_list)
        local[0xC0:0xC0 + len(blob)] = blob
        words = (
            # Barrier variant shares the plain list command in
            # this synchronous model, as with plain DMA.
            list_words(DATA_AT, LIST_AT, 24, 3, MFC_GETLB_CMD, 10)
            + list_words(DATA_AT, 0xC0, 24, 4, MFC_PUTLF_CMD, 11)
            + [bi(0)]
        )
        got = run_generated(words, bytes(guest), bytes(local))
        self.assertEqual(got["trapped"], "0", got)
        self.assertEqual(int(got["r10"]), 1 << 3)
        self.assertEqual(int(got["r11"]), 1 << 4)
        after_local = bytes.fromhex(got["local"])
        after_guest = bytes.fromhex(got["guest"])
        # Segments land consecutively, each 16-byte aligned: the
        # 4-byte segment sits at its effective-address offset
        # inside its quadword and the next segment starts a full
        # quadword later.
        self.assertEqual(after_local[0x100:0x120], big)
        self.assertEqual(after_local[0x124:0x128], b"\xde\xad\xbe\xef")
        self.assertEqual(after_local[0x130:0x140], tail)
        self.assertEqual(after_guest[0x600:0x620], big)
        self.assertEqual(after_guest[0x704:0x708], b"\xde\xad\xbe\xef")
        self.assertEqual(after_guest[0x800:0x810], tail)
        want_local = bytearray(local)
        want_local[0x100:0x120] = big
        want_local[0x124:0x128] = b"\xde\xad\xbe\xef"
        want_local[0x130:0x140] = tail
        self.assertEqual(after_local, bytes(want_local))
        want_guest = bytearray(guest)
        want_guest[0x600:0x620] = big
        want_guest[0x704:0x708] = b"\xde\xad\xbe\xef"
        want_guest[0x800:0x810] = tail
        self.assertEqual(after_guest, bytes(want_guest))

    def test_middle_element_out_of_bounds_transfers_nothing(self):
        guest = bytes((i & 0xFF) for i in range(GUEST_SIZE))
        elements = [(32, 0x200), (32, GUEST_SIZE - 16), (16, 0x500)]
        local = local_with_list(elements)
        self.assert_refused(
            list_words(DATA_AT, LIST_AT, 24, 1, MFC_GETL_CMD, 10)
            + [bi(0)], guest, local, "dma_out_of_bounds", 1)
        # A nonzero effective-address high half is outside the
        # arena for every element.
        self.assert_refused(
            list_words(DATA_AT, LIST_AT, 24, 1, MFC_GETL_CMD, 10,
                       eah=1) + [bi(0)],
            guest, local, "dma_out_of_bounds", 0)
        # Local segments running past the store refuse too.
        elements = [(32, 0x200), (32, 0x300)]
        local = local_with_list(elements)
        self.assert_refused(
            list_words(LS_SIZE - 32, LIST_AT, 16, 1, MFC_GETL_CMD,
                       10) + [bi(0)],
            guest, local, "dma_out_of_bounds", 1)

    def test_element_alignment_and_size_refused(self):
        guest = bytes(GUEST_SIZE)
        cases = [
            # 32-byte element, effective address not 16-aligned.
            ([(32, 0x204)], "dma_alignment"),
            # 4-byte element, not naturally aligned.
            ([(4, 0x402)], "dma_alignment"),
            # Sizes outside 1/2/4/8 and multiples of 16 to 16 KB.
            ([(0, 0x200)], "dma_size"),
            ([(24, 0x200)], "dma_size"),
            ([(16384 + 16, 0x200)], "dma_size"),
            # Stall-and-notify needs asynchronous list execution,
            # which this model refuses by name instead of faking.
            ([(32, 0x200, STALL)], "dma_list_stall_unsupported"),
            # Reserved element bits are not guessed at.
            ([(32, 0x200, 1 << 20)], "dma_list_element"),
        ]
        for elements, reason in cases:
            local = local_with_list(elements)
            self.assert_refused(
                list_words(DATA_AT, LIST_AT, 8, 1, MFC_GETL_CMD, 10)
                + [bi(0)], guest, local, reason, 0)

    def test_list_size_and_address_refused(self):
        guest = bytes(GUEST_SIZE)
        local = local_with_list([(32, 0x200)])
        # Empty list, non-multiple-of-8 list, and a list longer
        # than the documented 2048 elements (16 KB of elements).
        for list_size in (0, 12, 16384 + 8):
            self.assert_refused(
                list_words(DATA_AT, LIST_AT, list_size, 1,
                           MFC_GETL_CMD, 10) + [bi(0)],
                guest, local, "dma_size", -1)
        # The list itself must be 8-byte aligned in the store.
        self.assert_refused(
            list_words(DATA_AT, LIST_AT + 4, 8, 1, MFC_GETL_CMD, 10)
            + [bi(0)], guest, local, "dma_alignment", -1)
        # And lie wholly inside the store.
        self.assert_refused(
            list_words(DATA_AT, LS_SIZE - 8, 16, 1, MFC_GETL_CMD, 10)
            + [bi(0)], guest, local, "dma_out_of_bounds", -1)
        # The data buffer start must be 16-byte aligned.
        self.assert_refused(
            list_words(DATA_AT + 4, LIST_AT, 8, 1, MFC_GETL_CMD, 10)
            + [bi(0)], guest, local, "dma_alignment", -1)


if __name__ == "__main__":
    unittest.main()
