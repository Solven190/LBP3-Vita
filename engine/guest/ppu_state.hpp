#pragma once

#include <cstdint>
#include <optional>

#include "guest/guest_memory.hpp"

namespace lbp3 {

// State the recompiled PPU code runs against. One struct, no hidden
// globals, so a lifted function is testable on its own.
struct PpuState {
    std::uint64_t gpr[32] = {};
    // Condition register fields: -1 less, 0 equal, 1 greater.
    int cr[8] = {};
    std::uint64_t lr = 0;
    std::uint64_t ctr = 0;
    std::uint64_t pc = 0;

    // Set by lifted code when it cannot continue: an instruction the
    // lifter did not know, or a guest address outside the arena.
    bool trapped = false;
    std::uint64_t trap_address = 0;
    std::uint32_t trap_word = 0;
    const char* trap_reason = "";

    void trap(std::uint64_t address, std::uint32_t word) {
        trap_named(address, word, "instruction");
    }

    void trap_named(std::uint64_t address, std::uint32_t word,
                    const char* reason) {
        trapped = true;
        trap_address = address;
        trap_word = word;
        trap_reason = reason;
        pc = address;
    }

    void set_cr(int field, std::int64_t a, std::int64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
    }
    void set_cr_unsigned(int field, std::uint64_t a, std::uint64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
    }
    // Record form: CR0 from a 64-bit result against zero.
    void record(std::uint64_t value) {
        set_cr(0, static_cast<std::int64_t>(value), 0);
    }
    // Record form of a 32-bit instruction: CR0 from the low word.
    void record32(std::uint64_t value) {
        set_cr(0, static_cast<std::int64_t>(
                      static_cast<std::int32_t>(value)),
               0);
    }
};

// Big-endian guest loads and stores. The guest address is the arena
// offset; anything outside returns nothing and the caller traps.
inline std::optional<std::uint64_t> guest_load(const GuestMemory& memory,
                                               std::uint64_t address,
                                               int bytes) {
    if (address > memory.capacity() ||
        static_cast<std::uint64_t>(bytes) > memory.capacity() - address) {
        return std::nullopt;
    }
    const std::uint8_t* p = memory.data(static_cast<std::size_t>(address));
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) {
        value = (value << 8) | p[i];
    }
    return value;
}

inline bool guest_store(GuestMemory& memory, std::uint64_t address,
                        std::uint64_t value, int bytes) {
    if (address > memory.capacity() ||
        static_cast<std::uint64_t>(bytes) > memory.capacity() - address) {
        return false;
    }
    std::uint8_t* p = memory.data(static_cast<std::size_t>(address));
    for (int i = bytes - 1; i >= 0; --i) {
        p[i] = static_cast<std::uint8_t>(value & 0xFF);
        value >>= 8;
    }
    return true;
}

} // namespace lbp3
