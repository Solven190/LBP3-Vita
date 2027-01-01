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
// Transfers complete synchronously in this model, so fence and
// barrier command variants are accepted with the plain command:
// their ordering is trivially satisfied. Asynchronous timing,
// list DMA, atomic commands, mailboxes, signals and SPURS are
// not modelled; a request for any of them is refused by name,
// never guessed. The guest arena is addressed by offset, so an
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

    bool write_channel(std::uint32_t channel, std::uint32_t value);
    std::optional<std::uint32_t> read_channel(std::uint32_t channel);
    // Capacity of a channel. Command-parameter channels are
    // non-blocking and report one; an unimplemented channel
    // reports zero, as the SPU ISA documents for rchcnt.
    std::uint32_t channel_count(std::uint32_t channel) const;

    SpuDmaError last_error() const { return last_error_; }
    std::uint32_t last_error_channel() const {
        return last_error_channel_;
    }
    std::uint32_t last_error_value() const {
        return last_error_value_;
    }

private:
    bool refuse(SpuDmaError error, std::uint32_t channel,
                std::uint32_t value);
    bool issue(std::uint32_t cmd_value);

    LocalStore& store_;
    GuestMemory& guest_;

    // Command parameters, written before the command channel.
    std::uint32_t lsa_ = 0;
    std::uint32_t eah_ = 0;
    std::uint32_t eal_ = 0;
    std::uint32_t size_ = 0;
    std::uint32_t tag_id_ = 0;

    std::uint32_t tag_mask_ = 0;
    // Tag groups whose transfers have completed and whose status
    // has not been reported yet.
    std::uint32_t completed_tags_ = 0;
    // Status prepared by a tag update, waiting for the status
    // channel read that reports and clears it.
    std::optional<std::uint32_t> pending_status_;

    SpuDmaError last_error_ = SpuDmaError::None;
    std::uint32_t last_error_channel_ = 0;
    std::uint32_t last_error_value_ = 0;
};

} // namespace lbp3
