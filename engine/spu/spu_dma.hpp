#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "guest/guest_memory.hpp"
#include "spu/spu_state.hpp"

namespace lbp3 {

// Why a channel access or DMA request was refused. Every refusal
// is named, carries the channel and value that caused it, and
// changes no byte on either side: a request is validated whole
// before any transfer starts.
enum class SpuDmaError {
    None,
    ChannelUnsupported,
    ChannelDirection,
    TagStatNotReady,
    TagUpdateUnsupported,
    CmdUnsupported,
    TagOutOfRange,
    SizeUnsupported,
    Alignment,
    OutOfBounds,
    ListStallUnsupported,
    ListElement,
    MailboxFull,
    MailboxEmpty,
    SignalEmpty,
    AtomicStatNotReady,
    EventUnsupported,
    EventStatNotReady,
};

// Stable trap names for lifted code and logs.
const char* spu_dma_error_name(SpuDmaError error);

// MFC channel and DMA model for one recompiled SPU program.
//
// The program writes the documented command-parameter channels
// (local-store address, effective address high/low, size, tag,
// command) and the write to the command channel issues the
// transfer between the bounded local store and the bounded guest
// arena. Tag-group completion is waited on through the tag mask,
// tag update and tag status channels, as on hardware.
//
// List commands (GETL/PUTL) take their elements from the local
// store: the EAL channel addresses the list, the Size channel
// carries the list size in bytes, each 8-byte big-endian element
// holds a transfer size and the effective-address low half (the
// EAH channel supplies the high half for every element), and
// data segments land consecutively from the LSA channel value,
// each 16-byte aligned. The whole list is validated before a
// byte moves, and a refusal names the element that caused it.
//
// Mailboxes carry 32-bit messages between the program and the
// host: outbound (channel 28, one entry), inbound (29, four
// entries) and outbound interrupt (30, one entry; the interrupt
// itself is the host's business, the entry is modelled). The two
// signal notification registers (channels 3 and 4) are written
// by the host in overwrite or logical-OR mode and cleared by
// the program's read. Reading an empty mailbox or signal, or
// writing a full mailbox, would stall on hardware; lifted code
// cannot stall, so each is a named refusal with state unchanged
// (hardware would overwrite the last inbound entry instead; this
// model refuses rather than silently drop a message).
//
// Atomic commands work on one 128-byte cache line, 128-byte
// aligned on both sides: GETLLAR copies the guest line into the
// local store and reserves it, PUTLLC writes back only while
// the reservation stands (the reserved line unchanged since),
// and PUTLLUC writes unconditionally. The outcome is reported
// on the RdAtomicStat channel (27): 0 for success, 1 for a
// conditional write that found its reservation gone, in which
// case nothing was written. A DMA write overlapping the
// reserved line breaks the reservation, as a write from another
// processor would. Reading the status with none pending would
// stall on hardware; here it is a named refusal.
//
// Events synchronise the program on several sources at once
// through RdEventStat (0), WrEventMask (1), WrEventAck (2) and
// RdEventMask (11). Only bits whose sources this model has are
// supported: tag status update (0x001), inbound mailbox written
// (0x010), PU interrupt-mailbox available (0x040), PU mailbox
// available (0x080), signal 2 (0x100), signal 1 (0x200) and
// lock-line reservation lost (0x400). Modelled sources raise
// their bit (a host inbound-mailbox or signal write, a host
// draining an outbound mailbox, a tag update, a broken
// reservation) and the host can raise supported bits directly.
// Status reads report pending bits with the mask applied and
// clear nothing; only an acknowledge clears, and only the bits
// it names. A masked event stays pending unreported until
// unmasked. Masking, acknowledging or raising an unsupported
// bit (for example the decrementer, whose source is not
// modelled) refuses by name with state unchanged, as does
// reading status with nothing masked pending, which would
// block on hardware.
//
// Transfers complete synchronously in this model, so fence and
// barrier command variants are accepted with the plain command:
// their ordering is trivially satisfied. Asynchronous timing,
// stall-and-notify list elements and SPURS are not modelled; a
// request for any of them is refused by name, never guessed. The guest arena is addressed by offset, so an
// effective address outside it (including any nonzero high half
// the arena cannot hold) is out of bounds.
class SpuMfc {
public:
    SpuMfc(LocalStore& store, GuestMemory& guest)
        : store_(store), guest_(guest) {}

    // Channel numbers, from the public Cell channel assignment.
    static constexpr std::uint32_t kRdTagMask = 12;
    static constexpr std::uint32_t kLsa = 16;
    static constexpr std::uint32_t kEah = 17;
    static constexpr std::uint32_t kEal = 18;
    static constexpr std::uint32_t kSize = 19;
    static constexpr std::uint32_t kTagId = 20;
    static constexpr std::uint32_t kCmd = 21;
    static constexpr std::uint32_t kWrTagMask = 22;
    static constexpr std::uint32_t kWrTagUpdate = 23;
    static constexpr std::uint32_t kRdTagStat = 24;
    static constexpr std::uint32_t kRdSigNotify1 = 3;
    static constexpr std::uint32_t kRdSigNotify2 = 4;
    static constexpr std::uint32_t kWrOutMbox = 28;
    static constexpr std::uint32_t kRdInMbox = 29;
    static constexpr std::uint32_t kWrOutIntrMbox = 30;
    static constexpr std::uint32_t kRdAtomicStat = 27;
    static constexpr std::uint32_t kRdEventStat = 0;
    static constexpr std::uint32_t kWrEventMask = 1;
    static constexpr std::uint32_t kWrEventAck = 2;
    static constexpr std::uint32_t kRdEventMask = 11;

    // Supported event bits, from the public Cell assignment.
    static constexpr std::uint32_t kEventTagStatus = 0x001;
    static constexpr std::uint32_t kEventMailboxWritten = 0x010;
    static constexpr std::uint32_t kEventPuIntrMboxAvailable =
        0x040;
    static constexpr std::uint32_t kEventPuMboxAvailable = 0x080;
    static constexpr std::uint32_t kEventSignal2 = 0x100;
    static constexpr std::uint32_t kEventSignal1 = 0x200;
    static constexpr std::uint32_t kEventLlrLost = 0x400;
    static constexpr std::uint32_t kEventSupported =
        kEventTagStatus | kEventMailboxWritten |
        kEventPuIntrMboxAvailable | kEventPuMboxAvailable |
        kEventSignal2 | kEventSignal1 | kEventLlrLost;

    // How a host signal write combines with an unread register.
    enum class SignalMode { Overwrite, LogicalOr };

    bool write_channel(std::uint32_t channel, std::uint32_t value);
    std::optional<std::uint32_t> read_channel(std::uint32_t channel);
    // Capacity of a channel, as the SPU ISA documents for
    // rchcnt: entries waiting on a read channel, slots free on
    // a write channel. Command-parameter channels are
    // non-blocking and report one; an unimplemented channel
    // reports zero.
    std::uint32_t channel_count(std::uint32_t channel) const;

    // Host side of the mailboxes and signals. A refused call
    // returns false (or no value) with last_error named and
    // state unchanged.
    bool host_write_in_mbox(std::uint32_t value);
    std::optional<std::uint32_t> host_read_out_mbox();
    std::optional<std::uint32_t> host_read_out_intr_mbox();
    bool host_write_signal(std::uint32_t channel,
                           std::uint32_t value);
    bool host_set_signal_mode(std::uint32_t channel,
                              SignalMode mode);
    // Host event injection: raise supported event bits. An
    // unsupported bit refuses the whole request by name and
    // raises none of it.
    bool host_raise_event(std::uint32_t bits);

    SpuDmaError last_error() const { return last_error_; }
    std::uint32_t last_error_channel() const {
        return last_error_channel_;
    }
    std::uint32_t last_error_value() const {
        return last_error_value_;
    }
    // Index of the list element that caused the last refusal,
    // or -1 when the refusal was not about one element.
    int last_error_element() const { return last_error_element_; }

private:
    bool refuse(SpuDmaError error, std::uint32_t channel,
                std::uint32_t value, int element = -1);
    bool issue(std::uint32_t cmd_value);
    bool issue_list(std::uint32_t cmd_value, bool get);
    bool issue_atomic(std::uint32_t cmd_value,
                      std::uint32_t opcode);
    // A write overlapping the reserved line breaks it.
    void break_reservation(std::uint64_t ea, std::uint32_t size);

    LocalStore& store_;
    GuestMemory& guest_;

    // Command parameters, written before the command channel.
    std::uint32_t lsa_ = 0;
    std::uint32_t eah_ = 0;
    std::uint32_t eal_ = 0;
    std::uint32_t size_ = 0;
    std::uint32_t tag_id_ = 0;

    // Mailboxes: outbound and interrupt hold one entry each,
    // inbound is a four-entry queue (head index and count).
    std::optional<std::uint32_t> out_mbox_;
    std::optional<std::uint32_t> out_intr_mbox_;
    static constexpr std::size_t kInMboxCapacity = 4;
    std::uint32_t in_mbox_[kInMboxCapacity] = {};
    std::size_t in_mbox_head_ = 0;
    std::size_t in_mbox_count_ = 0;

    // Signal registers: pending value (a written zero counts),
    // cleared by the program's read, and per-register mode.
    std::optional<std::uint32_t> signal_[2];
    SignalMode signal_mode_[2] = {SignalMode::Overwrite,
                                  SignalMode::Overwrite};

    std::uint32_t tag_mask_ = 0;
    std::uint32_t event_mask_ = 0;
    std::uint32_t event_pending_ = 0;
    // Tag groups whose transfers have completed and whose status
    // has not been reported yet.
    std::uint32_t completed_tags_ = 0;
    // Status prepared by a tag update, waiting for the status
    // channel read that reports and clears it.
    std::optional<std::uint32_t> pending_status_;

    // Atomic reservation: guest line address and its bytes as
    // reserved, plus the status waiting on RdAtomicStat.
    static constexpr std::uint32_t kAtomicLine = 128;
    std::optional<std::uint64_t> reserved_ea_;
    std::uint8_t reserved_line_[kAtomicLine] = {};
    std::optional<std::uint32_t> atomic_status_;

    SpuDmaError last_error_ = SpuDmaError::None;
    std::uint32_t last_error_channel_ = 0;
    std::uint32_t last_error_value_ = 0;
    int last_error_element_ = -1;
};

} // namespace lbp3
