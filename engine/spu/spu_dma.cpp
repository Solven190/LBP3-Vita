#include "spu/spu_dma.hpp"

#include <cstring>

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

// Tag update requests: immediate, any group, all groups.
constexpr std::uint32_t kTagUpdateImmediate = 0;
constexpr std::uint32_t kTagUpdateAny = 1;
constexpr std::uint32_t kTagUpdateAll = 2;

constexpr std::uint32_t kMaxTransfer = 16 * 1024;
constexpr std::uint32_t kMaxTag = 31;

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
        return true;
    default:
        return false;
    }
}

bool is_read_channel(std::uint32_t channel) {
    return channel == SpuMfc::kRdTagMask ||
           channel == SpuMfc::kRdTagStat;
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
    }
    return "dma_unknown";
}

bool SpuMfc::refuse(SpuDmaError error, std::uint32_t channel,
                    std::uint32_t value) {
    last_error_ = error;
    last_error_channel_ = channel;
    last_error_value_ = value;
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
    if (channel == kRdTagStat) {
        return pending_status_ ? 1 : 0;
    }
    if (is_write_channel(channel) || is_read_channel(channel)) {
        return 1;
    }
    return 0;
}

bool SpuMfc::issue(std::uint32_t cmd_value) {
    const std::uint32_t opcode = cmd_value & 0xFF;
    const bool get = opcode == kCmdGet ||
                     opcode == kCmdGetBarrier ||
                     opcode == kCmdGetFence;
    const bool put = opcode == kCmdPut ||
                     opcode == kCmdPutBarrier ||
                     opcode == kCmdPutFence;
    if (!get && !put) {
        return refuse(SpuDmaError::CmdUnsupported, kCmd, cmd_value);
    }
    if (tag_id_ > kMaxTag) {
        return refuse(SpuDmaError::TagOutOfRange, kTagId, tag_id_);
    }
    // Documented sizes: 1, 2, 4 or 8 bytes naturally aligned with
    // matching low address bits, or a multiple of 16 bytes up to
    // 16 KB with both addresses 16-byte aligned.
    const bool small = size_ == 1 || size_ == 2 || size_ == 4 ||
                       size_ == 8;
    const bool quad = size_ >= 16 && size_ <= kMaxTransfer &&
                      size_ % 16 == 0;
    if (!small && !quad) {
        return refuse(SpuDmaError::SizeUnsupported, kSize, size_);
    }
    const std::uint64_t ea =
        (static_cast<std::uint64_t>(eah_) << 32) | eal_;
    if (small) {
        if ((lsa_ & 0xF) != (eal_ & 0xF) ||
            lsa_ % size_ != 0 || eal_ % size_ != 0) {
            return refuse(SpuDmaError::Alignment, kLsa, lsa_);
        }
    } else if (lsa_ % 16 != 0 || eal_ % 16 != 0) {
        return refuse(SpuDmaError::Alignment, kLsa, lsa_);
    }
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
    }
    completed_tags_ |= std::uint32_t{1} << tag_id_;
    return true;
}

} // namespace lbp3
