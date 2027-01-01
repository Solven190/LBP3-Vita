#include "spu/spu_dma.hpp"

#include <cstring>
#include <vector>

namespace lbp3 {
namespace {

// MFC command opcodes, from the public Cell documentation. The
// low byte of the command-channel value is the opcode; the class
// identifier above it does not change the transfer here.
constexpr std::uint32_t kCmdPut = 0x20;
constexpr std::uint32_t kCmdPutBarrier = 0x21;
constexpr std::uint32_t kCmdPutFence = 0x22;
constexpr std::uint32_t kCmdGet = 0x40;
constexpr std::uint32_t kCmdGetBarrier = 0x41;
constexpr std::uint32_t kCmdGetFence = 0x42;
constexpr std::uint32_t kCmdPutList = 0x24;
constexpr std::uint32_t kCmdPutListBarrier = 0x25;
constexpr std::uint32_t kCmdPutListFence = 0x26;
constexpr std::uint32_t kCmdGetList = 0x44;
constexpr std::uint32_t kCmdGetListBarrier = 0x45;
constexpr std::uint32_t kCmdGetListFence = 0x46;
constexpr std::uint32_t kCmdPutLlUc = 0xB0;
constexpr std::uint32_t kCmdPutLlC = 0xB4;
constexpr std::uint32_t kCmdGetLlAr = 0xD0;

// Tag update requests: immediate, any group, all groups.
constexpr std::uint32_t kTagUpdateImmediate = 0;
constexpr std::uint32_t kTagUpdateAny = 1;
constexpr std::uint32_t kTagUpdateAll = 2;

constexpr std::uint32_t kMaxTransfer = 16 * 1024;
// A list holds at most 2048 elements of 8 bytes each.
constexpr std::uint32_t kMaxListSize = 16 * 1024;
constexpr std::uint32_t kListElementSize = 8;
// Element first word: stall-and-notify flag, reserved bits, then
// the transfer size in the low half.
constexpr std::uint32_t kElementStall = 1u << 31;
constexpr std::uint32_t kElementReserved = 0x7FFF0000u;
constexpr std::uint32_t kMaxTag = 31;

// Documented transfer sizes: 1, 2, 4 or 8 bytes naturally
// aligned with matching low address bits, or a multiple of 16
// bytes up to 16 KB with both addresses 16-byte aligned.
SpuDmaError validate_transfer(std::uint32_t size,
                              std::uint32_t local_addr,
                              std::uint32_t ea_low) {
    const bool small = size == 1 || size == 2 || size == 4 ||
                       size == 8;
    const bool quad = size >= 16 && size <= kMaxTransfer &&
                      size % 16 == 0;
    if (!small && !quad) {
        return SpuDmaError::SizeUnsupported;
    }
    if (small) {
        if ((local_addr & 0xF) != (ea_low & 0xF) ||
            local_addr % size != 0 || ea_low % size != 0) {
            return SpuDmaError::Alignment;
        }
    } else if (local_addr % 16 != 0 || ea_low % 16 != 0) {
        return SpuDmaError::Alignment;
    }
    return SpuDmaError::None;
}

bool is_write_channel(std::uint32_t channel) {
    switch (channel) {
    case SpuMfc::kLsa:
    case SpuMfc::kEah:
    case SpuMfc::kEal:
    case SpuMfc::kSize:
    case SpuMfc::kTagId:
    case SpuMfc::kCmd:
    case SpuMfc::kWrTagMask:
    case SpuMfc::kWrTagUpdate:
    case SpuMfc::kWrOutMbox:
    case SpuMfc::kWrOutIntrMbox:
    case SpuMfc::kWrEventMask:
    case SpuMfc::kWrEventAck:
        return true;
    default:
        return false;
    }
}

bool is_read_channel(std::uint32_t channel) {
    return channel == SpuMfc::kRdTagMask ||
           channel == SpuMfc::kRdTagStat ||
           channel == SpuMfc::kRdInMbox ||
           channel == SpuMfc::kRdSigNotify1 ||
           channel == SpuMfc::kRdSigNotify2 ||
           channel == SpuMfc::kRdAtomicStat ||
           channel == SpuMfc::kRdEventStat ||
           channel == SpuMfc::kRdEventMask;
}

} // namespace

const char* spu_dma_error_name(SpuDmaError error) {
    switch (error) {
    case SpuDmaError::None:
        return "none";
    case SpuDmaError::ChannelUnsupported:
        return "channel_unsupported";
    case SpuDmaError::ChannelDirection:
        return "channel_direction";
    case SpuDmaError::TagStatNotReady:
        return "tag_stat_not_ready";
    case SpuDmaError::TagUpdateUnsupported:
        return "tag_update_unsupported";
    case SpuDmaError::CmdUnsupported:
        return "dma_cmd_unsupported";
    case SpuDmaError::TagOutOfRange:
        return "dma_tag";
    case SpuDmaError::SizeUnsupported:
        return "dma_size";
    case SpuDmaError::Alignment:
        return "dma_alignment";
    case SpuDmaError::OutOfBounds:
        return "dma_out_of_bounds";
    case SpuDmaError::ListStallUnsupported:
        return "dma_list_stall_unsupported";
    case SpuDmaError::ListElement:
        return "dma_list_element";
    case SpuDmaError::MailboxFull:
        return "mailbox_full";
    case SpuDmaError::MailboxEmpty:
        return "mailbox_empty";
    case SpuDmaError::SignalEmpty:
        return "signal_empty";
    case SpuDmaError::AtomicStatNotReady:
        return "atomic_stat_not_ready";
    case SpuDmaError::EventUnsupported:
        return "event_unsupported";
    case SpuDmaError::EventStatNotReady:
        return "event_stat_not_ready";
    }
    return "dma_unknown";
}

bool SpuMfc::refuse(SpuDmaError error, std::uint32_t channel,
                    std::uint32_t value, int element) {
    last_error_ = error;
    last_error_channel_ = channel;
    last_error_value_ = value;
    last_error_element_ = element;
    return false;
}

bool SpuMfc::write_channel(std::uint32_t channel,
                           std::uint32_t value) {
    if (is_read_channel(channel)) {
        return refuse(SpuDmaError::ChannelDirection, channel, value);
    }
    if (!is_write_channel(channel)) {
        return refuse(SpuDmaError::ChannelUnsupported, channel,
                      value);
    }
    switch (channel) {
    case kLsa:
        lsa_ = value;
        return true;
    case kEah:
        eah_ = value;
        return true;
    case kEal:
        eal_ = value;
        return true;
    case kSize:
        size_ = value;
        return true;
    case kTagId:
        tag_id_ = value;
        return true;
    case kCmd:
        return issue(value);
    case kWrTagMask:
        tag_mask_ = value;
        return true;
    case kWrTagUpdate:
        if (value != kTagUpdateImmediate &&
            value != kTagUpdateAny && value != kTagUpdateAll) {
            return refuse(SpuDmaError::TagUpdateUnsupported, channel,
                          value);
        }
        // Transfers complete synchronously, so every requested
        // group that has completed is reported at once; any and
        // all differ only when a transfer is still in flight,
        // which this model does not have yet.
        pending_status_ = completed_tags_ & tag_mask_;
        event_pending_ |= kEventTagStatus;
        return true;
    case kWrOutMbox:
        if (out_mbox_) {
            return refuse(SpuDmaError::MailboxFull, channel, value);
        }
        out_mbox_ = value;
        return true;
    case kWrOutIntrMbox:
        if (out_intr_mbox_) {
            return refuse(SpuDmaError::MailboxFull, channel, value);
        }
        out_intr_mbox_ = value;
        return true;
    case kWrEventMask:
        if (value & ~kEventSupported) {
            return refuse(SpuDmaError::EventUnsupported, channel,
                          value);
        }
        event_mask_ = value;
        return true;
    case kWrEventAck:
        if (value & ~kEventSupported) {
            return refuse(SpuDmaError::EventUnsupported, channel,
                          value);
        }
        event_pending_ &= ~value;
        return true;
    default:
        return refuse(SpuDmaError::ChannelUnsupported, channel,
                      value);
    }
}

std::optional<std::uint32_t> SpuMfc::read_channel(
    std::uint32_t channel) {
    if (is_write_channel(channel)) {
        refuse(SpuDmaError::ChannelDirection, channel, 0);
        return std::nullopt;
    }
    if (!is_read_channel(channel)) {
        refuse(SpuDmaError::ChannelUnsupported, channel, 0);
        return std::nullopt;
    }
    if (channel == kRdTagMask) {
        return tag_mask_;
    }
    if (channel == kRdInMbox) {
        if (in_mbox_count_ == 0) {
            refuse(SpuDmaError::MailboxEmpty, channel, 0);
            return std::nullopt;
        }
        std::uint32_t value = in_mbox_[in_mbox_head_];
        in_mbox_head_ = (in_mbox_head_ + 1) % kInMboxCapacity;
        --in_mbox_count_;
        return value;
    }
    if (channel == kRdSigNotify1 || channel == kRdSigNotify2) {
        std::optional<std::uint32_t>& reg =
            signal_[channel - kRdSigNotify1];
        if (!reg) {
            refuse(SpuDmaError::SignalEmpty, channel, 0);
            return std::nullopt;
        }
        std::uint32_t value = *reg;
        reg.reset();
        return value;
    }
    if (channel == kRdAtomicStat) {
        if (!atomic_status_) {
            refuse(SpuDmaError::AtomicStatNotReady, channel, 0);
            return std::nullopt;
        }
        std::uint32_t status = *atomic_status_;
        atomic_status_.reset();
        return status;
    }
    if (channel == kRdEventMask) {
        return event_mask_;
    }
    if (channel == kRdEventStat) {
        const std::uint32_t reported =
            event_pending_ & event_mask_;
        if (reported == 0) {
            refuse(SpuDmaError::EventStatNotReady, channel, 0);
            return std::nullopt;
        }
        return reported;
    }
    // Tag status: reading it with no update requested would block
    // on hardware. Lifted code cannot block, so it is a named
    // refusal instead of an invented status.
    if (!pending_status_) {
        refuse(SpuDmaError::TagStatNotReady, channel, 0);
        return std::nullopt;
    }
    std::uint32_t status = *pending_status_;
    pending_status_.reset();
    completed_tags_ &= ~status;
    return status;
}

std::uint32_t SpuMfc::channel_count(std::uint32_t channel) const {
    switch (channel) {
    case kRdTagStat:
        return pending_status_ ? 1 : 0;
    case kRdAtomicStat:
        return atomic_status_ ? 1 : 0;
    case kRdEventStat:
        return (event_pending_ & event_mask_) != 0 ? 1 : 0;
    case kWrOutMbox:
        return out_mbox_ ? 0 : 1;
    case kWrOutIntrMbox:
        return out_intr_mbox_ ? 0 : 1;
    case kRdInMbox:
        return static_cast<std::uint32_t>(in_mbox_count_);
    case kRdSigNotify1:
        return signal_[0] ? 1 : 0;
    case kRdSigNotify2:
        return signal_[1] ? 1 : 0;
    default:
        break;
    }
    if (is_write_channel(channel) || is_read_channel(channel)) {
        return 1;
    }
    return 0;
}

bool SpuMfc::host_write_in_mbox(std::uint32_t value) {
    if (in_mbox_count_ == kInMboxCapacity) {
        return refuse(SpuDmaError::MailboxFull, kRdInMbox, value);
    }
    in_mbox_[(in_mbox_head_ + in_mbox_count_) % kInMboxCapacity] =
        value;
    ++in_mbox_count_;
    event_pending_ |= kEventMailboxWritten;
    return true;
}

std::optional<std::uint32_t> SpuMfc::host_read_out_mbox() {
    if (!out_mbox_) {
        refuse(SpuDmaError::MailboxEmpty, kWrOutMbox, 0);
        return std::nullopt;
    }
    std::uint32_t value = *out_mbox_;
    out_mbox_.reset();
    event_pending_ |= kEventPuMboxAvailable;
    return value;
}

std::optional<std::uint32_t> SpuMfc::host_read_out_intr_mbox() {
    if (!out_intr_mbox_) {
        refuse(SpuDmaError::MailboxEmpty, kWrOutIntrMbox, 0);
        return std::nullopt;
    }
    std::uint32_t value = *out_intr_mbox_;
    out_intr_mbox_.reset();
    event_pending_ |= kEventPuIntrMboxAvailable;
    return value;
}

bool SpuMfc::host_write_signal(std::uint32_t channel,
                               std::uint32_t value) {
    if (channel != kRdSigNotify1 && channel != kRdSigNotify2) {
        return refuse(SpuDmaError::ChannelUnsupported, channel,
                      value);
    }
    const std::size_t index = channel - kRdSigNotify1;
    if (signal_mode_[index] == SignalMode::LogicalOr &&
        signal_[index]) {
        signal_[index] = *signal_[index] | value;
    } else {
        signal_[index] = value;
    }
    event_pending_ |=
        index == 0 ? kEventSignal1 : kEventSignal2;
    return true;
}

bool SpuMfc::host_set_signal_mode(std::uint32_t channel,
                                  SignalMode mode) {
    if (channel != kRdSigNotify1 && channel != kRdSigNotify2) {
        return refuse(SpuDmaError::ChannelUnsupported, channel, 0);
    }
    signal_mode_[channel - kRdSigNotify1] = mode;
    return true;
}

bool SpuMfc::host_raise_event(std::uint32_t bits) {
    if (bits & ~kEventSupported) {
        return refuse(SpuDmaError::EventUnsupported, kRdEventStat,
                      bits);
    }
    event_pending_ |= bits;
    return true;
}

bool SpuMfc::issue(std::uint32_t cmd_value) {
    const std::uint32_t opcode = cmd_value & 0xFF;
    const bool get = opcode == kCmdGet ||
                     opcode == kCmdGetBarrier ||
                     opcode == kCmdGetFence;
    const bool put = opcode == kCmdPut ||
                     opcode == kCmdPutBarrier ||
                     opcode == kCmdPutFence;
    const bool get_list = opcode == kCmdGetList ||
                          opcode == kCmdGetListBarrier ||
                          opcode == kCmdGetListFence;
    const bool put_list = opcode == kCmdPutList ||
                          opcode == kCmdPutListBarrier ||
                          opcode == kCmdPutListFence;
    if (get_list || put_list) {
        return issue_list(cmd_value, get_list);
    }
    if (opcode == kCmdGetLlAr || opcode == kCmdPutLlC ||
        opcode == kCmdPutLlUc) {
        return issue_atomic(cmd_value, opcode);
    }
    if (!get && !put) {
        return refuse(SpuDmaError::CmdUnsupported, kCmd, cmd_value);
    }
    if (tag_id_ > kMaxTag) {
        return refuse(SpuDmaError::TagOutOfRange, kTagId, tag_id_);
    }
    const SpuDmaError invalid =
        validate_transfer(size_, lsa_, eal_);
    if (invalid == SpuDmaError::SizeUnsupported) {
        return refuse(invalid, kSize, size_);
    }
    if (invalid != SpuDmaError::None) {
        return refuse(invalid, kLsa, lsa_);
    }
    const std::uint64_t ea =
        (static_cast<std::uint64_t>(eah_) << 32) | eal_;
    if (lsa_ > store_.capacity() ||
        size_ > store_.capacity() - lsa_ ||
        ea > guest_.capacity() || size_ > guest_.capacity() - ea) {
        return refuse(SpuDmaError::OutOfBounds, kCmd, cmd_value);
    }
    // Everything is validated; only now does a byte move.
    std::uint8_t* local = store_.data(lsa_);
    std::uint8_t* guest =
        guest_.data(static_cast<std::size_t>(ea));
    if (get) {
        std::memcpy(local, guest, size_);
    } else {
        std::memcpy(guest, local, size_);
        break_reservation(ea, size_);
    }
    completed_tags_ |= std::uint32_t{1} << tag_id_;
    return true;
}


bool SpuMfc::issue_list(std::uint32_t cmd_value, bool get) {
    if (tag_id_ > kMaxTag) {
        return refuse(SpuDmaError::TagOutOfRange, kTagId, tag_id_);
    }
    // The Size channel carries the list size in bytes: a whole
    // number of 8-byte elements, at least one, at most 2048.
    if (size_ == 0 || size_ % kListElementSize != 0 ||
        size_ > kMaxListSize) {
        return refuse(SpuDmaError::SizeUnsupported, kSize, size_);
    }
    // LSA is the data buffer start, 16-byte aligned; EAL
    // addresses the list itself in the local store, 8-byte
    // aligned and wholly inside it.
    if (lsa_ % 16 != 0) {
        return refuse(SpuDmaError::Alignment, kLsa, lsa_);
    }
    if (eal_ % kListElementSize != 0) {
        return refuse(SpuDmaError::Alignment, kEal, eal_);
    }
    if (eal_ > store_.capacity() ||
        size_ > store_.capacity() - eal_) {
        return refuse(SpuDmaError::OutOfBounds, kEal, eal_);
    }
    // Snapshot and validate every element before a byte moves,
    // so one bad element anywhere transfers nothing.
    struct Element {
        std::uint32_t size;
        std::uint64_t ea;
        std::uint64_t local_addr;
    };
    std::vector<Element> elements;
    elements.reserve(size_ / kListElementSize);
    std::uint64_t cursor = lsa_;
    const std::uint8_t* list = store_.data(eal_);
    for (std::uint32_t i = 0; i < size_ / kListElementSize; ++i) {
        const std::uint8_t* raw = list + i * kListElementSize;
        std::uint32_t first = 0;
        std::uint32_t ea_low = 0;
        for (int b = 0; b < 4; ++b) {
            first = (first << 8) | raw[b];
            ea_low = (ea_low << 8) | raw[4 + b];
        }
        const int index = static_cast<int>(i);
        if (first & kElementStall) {
            // Suspending and resuming a list needs asynchronous
            // execution and the stall channels, not modelled.
            return refuse(SpuDmaError::ListStallUnsupported, kCmd,
                          cmd_value, index);
        }
        if (first & kElementReserved) {
            return refuse(SpuDmaError::ListElement, kCmd, cmd_value,
                          index);
        }
        const std::uint32_t size = first & 0xFFFF;
        // Each segment starts 16-byte aligned; a small transfer
        // sits at its effective-address offset in the quadword.
        const std::uint64_t local_addr = cursor | (ea_low & 0xF);
        const SpuDmaError invalid = validate_transfer(
            size, static_cast<std::uint32_t>(local_addr), ea_low);
        if (invalid != SpuDmaError::None) {
            return refuse(invalid, kCmd, cmd_value, index);
        }
        const std::uint64_t ea =
            (static_cast<std::uint64_t>(eah_) << 32) | ea_low;
        if (local_addr > store_.capacity() ||
            size > store_.capacity() - local_addr ||
            ea > guest_.capacity() ||
            size > guest_.capacity() - ea) {
            return refuse(SpuDmaError::OutOfBounds, kCmd, cmd_value,
                          index);
        }
        elements.push_back({size, ea, local_addr});
        cursor += size < 16 ? 16 : size;
    }
    // Everything is validated; only now do bytes move.
    for (const Element& element : elements) {
        std::uint8_t* local = store_.data(
            static_cast<std::size_t>(element.local_addr));
        std::uint8_t* guest =
            guest_.data(static_cast<std::size_t>(element.ea));
        if (get) {
            std::memcpy(local, guest, element.size);
        } else {
            std::memcpy(guest, local, element.size);
            break_reservation(element.ea, element.size);
        }
    }
    completed_tags_ |= std::uint32_t{1} << tag_id_;
    return true;
}

void SpuMfc::break_reservation(std::uint64_t ea,
                               std::uint32_t size) {
    if (reserved_ea_ && ea < *reserved_ea_ + kAtomicLine &&
        *reserved_ea_ < ea + size) {
        reserved_ea_.reset();
        event_pending_ |= kEventLlrLost;
    }
}

bool SpuMfc::issue_atomic(std::uint32_t cmd_value,
                          std::uint32_t opcode) {
    if (tag_id_ > kMaxTag) {
        return refuse(SpuDmaError::TagOutOfRange, kTagId, tag_id_);
    }
    // Atomic transfers are exactly one 128-byte cache line,
    // 128-byte aligned in the local store and in guest memory.
    if (size_ != kAtomicLine) {
        return refuse(SpuDmaError::SizeUnsupported, kSize, size_);
    }
    if (lsa_ % kAtomicLine != 0) {
        return refuse(SpuDmaError::Alignment, kLsa, lsa_);
    }
    if (eal_ % kAtomicLine != 0) {
        return refuse(SpuDmaError::Alignment, kEal, eal_);
    }
    const std::uint64_t ea =
        (static_cast<std::uint64_t>(eah_) << 32) | eal_;
    if (lsa_ > store_.capacity() ||
        kAtomicLine > store_.capacity() - lsa_ ||
        ea > guest_.capacity() ||
        kAtomicLine > guest_.capacity() - ea) {
        return refuse(SpuDmaError::OutOfBounds, kCmd, cmd_value);
    }
    // Everything is validated; only now does a byte move.
    std::uint8_t* local = store_.data(lsa_);
    std::uint8_t* guest =
        guest_.data(static_cast<std::size_t>(ea));
    if (opcode == kCmdGetLlAr) {
        std::memcpy(local, guest, kAtomicLine);
        std::memcpy(reserved_line_, guest, kAtomicLine);
        reserved_ea_ = ea;
        atomic_status_ = 0;
    } else if (opcode == kCmdPutLlUc) {
        std::memcpy(guest, local, kAtomicLine);
        break_reservation(ea, kAtomicLine);
        atomic_status_ = 0;
    } else {
        // PUTLLC writes only while the reservation stands: same
        // line, bytes unchanged since it was reserved. Failure
        // is reported by status, never by writing anyway.
        const bool stands = reserved_ea_ && *reserved_ea_ == ea &&
            std::memcmp(guest, reserved_line_, kAtomicLine) == 0;
        if (stands) {
            std::memcpy(guest, local, kAtomicLine);
            atomic_status_ = 0;
        } else {
            atomic_status_ = 1;
        }
        reserved_ea_.reset();
    }
    completed_tags_ |= std::uint32_t{1} << tag_id_;
    return true;
}

} // namespace lbp3
