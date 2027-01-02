#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "guest/guest_memory.hpp"

namespace lbp3 {

// State the recompiled PPU code runs against. One struct, no hidden
// globals, so a lifted function is testable on its own.
struct PpuState {
    std::uint64_t gpr[32] = {};
    // Floating-point registers hold doubles; single-precision
    // results are stored rounded to float, then widened exactly.
    double fpr[32] = {};
    // VMX vector registers as lane bits, so load, store and move
    // preserve NaN payloads exactly. Lane 0 is the leftmost
    // element, at the lowest guest address.
    std::uint32_t vr[32][4] = {};
    // Condition register fields: -1 less, 0 equal, 1 greater,
    // 2 unordered (floating-point compare with a NaN).
    int cr[8] = {};
    // Raw CR bits per field (LT=8, GT=4, EQ=2, SO=1), kept in
    // sync by the setters; CR logic instructions work on these.
    unsigned cr_bits[8] = {};
    bool xer_ca = false;
    std::uint64_t time_base = 0;  // mftb counter, monotonic model
    bool reserve_valid = false;  // lwarx/ldarx reservation
    std::uint64_t reserve_address = 0;  // XER carry bit, carry/borrow family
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

    void sync_cr_bits(int field) {
        cr_bits[field] = cr[field] < 0 ? 8u
                         : cr[field] == 1 ? 4u
                         : cr[field] == 0 ? 2u : 1u;
    }
    void set_cr(int field, std::int64_t a, std::int64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
        sync_cr_bits(field);
    }
    void set_cr_unsigned(int field, std::uint64_t a, std::uint64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
        sync_cr_bits(field);
    }
    void set_cr_float(int field, double a, double b) {
        cr[field] = (std::isnan(a) || std::isnan(b)) ? 2
                    : (a < b) ? -1 : (a > b) ? 1 : 0;
        sync_cr_bits(field);
    }
    bool cr_bit(int bit) const {
        return (cr_bits[bit / 4] >> (3 - bit % 4)) & 1u;
    }
    void set_cr_bit(int bit, bool value) {
        unsigned mask = 1u << (3 - bit % 4);
        if (value) cr_bits[bit / 4] |= mask;
        else cr_bits[bit / 4] &= ~mask;
        unsigned bits = cr_bits[bit / 4];
        cr[bit / 4] = bits == 8 ? -1 : bits == 4 ? 1
                      : bits == 2 ? 0 : 2;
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

// Quadword vector access for lifted VMX code. The effective
// address is aligned down to 16 bytes, as documented: the low
// four bits are ignored. Bounds are checked for the whole
// quadword first, so a failed access changes nothing.
inline std::optional<std::array<std::uint32_t, 4>>
guest_load_vector(const GuestMemory& memory, std::uint64_t address) {
    address &= ~std::uint64_t{15};
    if (address > memory.capacity() ||
        16 > memory.capacity() - address) {
        return std::nullopt;
    }
    std::array<std::uint32_t, 4> lanes = {};
    for (int lane = 0; lane < 4; ++lane) {
        lanes[lane] = static_cast<std::uint32_t>(
            *guest_load(memory, address + 4 * lane, 4));
    }
    return lanes;
}

inline bool guest_store_vector(
    GuestMemory& memory, std::uint64_t address,
    const std::uint32_t (&lanes)[4]) {
    address &= ~std::uint64_t{15};
    if (address > memory.capacity() ||
        16 > memory.capacity() - address) {
        return false;
    }
    for (int lane = 0; lane < 4; ++lane) {
        guest_store(memory, address + 4 * lane, lanes[lane], 4);
    }
    return true;
}

// Floating-point conversions for lifted code. Overflow saturates
// and a NaN converts to the most negative value, as documented.
// The non-z forms round to nearest even; FPSCR rounding-mode
// control is not modelled yet. The 32-bit result is sign-extended
// into the register.
inline double fp_convert_to_int(double value, bool wide, bool trunc) {
    const std::int64_t lo = wide
        ? std::numeric_limits<std::int64_t>::min() : -2147483648LL;
    const std::int64_t hi = wide
        ? std::numeric_limits<std::int64_t>::max() : 2147483647LL;
    if (std::isnan(value)) {
        return std::bit_cast<double>(static_cast<std::uint64_t>(lo));
    }
    const double rounded = trunc ? std::trunc(value)
                                 : std::nearbyint(value);
    std::int64_t result;
    if (rounded <= static_cast<double>(lo)) {
        result = lo;
    } else if (rounded >= 9223372036854775808.0 ||
               (!wide && rounded > static_cast<double>(hi))) {
        result = hi;
    } else {
        result = static_cast<std::int64_t>(rounded);
    }
    return std::bit_cast<double>(static_cast<std::uint64_t>(result));
}

inline double fp_convert_from_int(double value) {
    return static_cast<double>(
        std::bit_cast<std::int64_t>(value));
}

} // namespace lbp3
