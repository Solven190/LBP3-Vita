#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>

#include "guest/guest_memory.hpp"

namespace lbp3 {

#if defined(__GNUC__)
#define LBP3_NOINLINE __attribute__((noinline))
#else
#define LBP3_NOINLINE
#endif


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
    // VSCR SAT: sticky, set by a saturating vector instruction
    // whose result clamped, cleared only by mtvscr.
    bool vscr_sat = false;
    // FPSCR as plain storage: exception summary bits are not
    // recomputed and rounding modes do not change arithmetic yet.
    std::uint32_t fpscr = 0;
    std::uint32_t vrsave = 0;  // SPR 256, no hardware effect
    std::uint64_t time_base = 0;  // mftb counter, monotonic model
    bool reserve_valid = false;  // lwarx/ldarx reservation
    std::uint64_t reserve_address = 0;  // XER carry bit, carry/borrow family
    std::uint64_t lr = 0;
    std::uint64_t ctr = 0;
    std::uint64_t pc = 0;

    // Installed by the dispatcher: lifted sc instructions call this
    // with the syscall number in gpr[11]. Empty means no kernel is
    // bound and sc traps by name instead of guessing a result.
    std::function<void(PpuState&, GuestMemory&)> syscall_handler;

    // Set by lifted code when it cannot continue: an instruction the
    // lifter did not know, or a guest address outside the arena.
    bool trapped = false;
    std::uint64_t trap_address = 0;
    std::uint32_t trap_word = 0;
    const char* trap_reason = "";
    std::uint32_t thread_id = 1;  // main guest thread
    bool yielded = false;  // cooperative scheduling point

    LBP3_NOINLINE void trap(std::uint64_t address, std::uint32_t word) {
        trap_named(address, word, "instruction");
    }

    LBP3_NOINLINE void trap_named(std::uint64_t address, std::uint32_t word,
                    const char* reason) {
        trapped = true;
        trap_address = address;
        trap_word = word;
        trap_reason = reason;
        pc = address;
    }

    LBP3_NOINLINE void sync_cr_bits(int field) {
        cr_bits[field] = cr[field] < 0 ? 8u
                         : cr[field] == 1 ? 4u
                         : cr[field] == 0 ? 2u : 1u;
    }
    LBP3_NOINLINE void set_cr(int field, std::int64_t a, std::int64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
        sync_cr_bits(field);
    }
    LBP3_NOINLINE void set_cr_unsigned(int field, std::uint64_t a, std::uint64_t b) {
        cr[field] = (a < b) ? -1 : (a > b) ? 1 : 0;
        sync_cr_bits(field);
    }
    LBP3_NOINLINE void set_cr_float(int field, double a, double b) {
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
    LBP3_NOINLINE void record(std::uint64_t value) {
        set_cr(0, static_cast<std::int64_t>(value), 0);
    }
    // Record form of a 32-bit instruction: CR0 from the low word.
    LBP3_NOINLINE void record32(std::uint64_t value) {
        set_cr(0, static_cast<std::int64_t>(
                      static_cast<std::int32_t>(value)),
               0);
    }
};

// Shared helpers for lifted code. They are not inlined: one copy
// per translation unit instead of the same bounds, endian and
// carry code at every instruction, which keeps recompiled code
// inside its size budget. Portable C++20 only; 32-bit ARM has no
// __int128.
struct CarryResult {
    std::uint64_t value;
    bool carry;
};

LBP3_NOINLINE inline CarryResult add_carry(std::uint64_t a,
                                           std::uint64_t b) {
    std::uint64_t value = a + b;
    return {value, value < a};
}

LBP3_NOINLINE inline CarryResult add_carry(std::uint64_t a,
                                           std::uint64_t b,
                                           std::uint64_t c) {
    CarryResult first = add_carry(a, b);
    CarryResult second = add_carry(first.value, c);
    return {second.value, first.carry || second.carry};
}

// High 64 bits of a 64x64 multiply, from 32-bit halves.
LBP3_NOINLINE inline std::uint64_t mulhi_u64(std::uint64_t a,
                                             std::uint64_t b) {
    std::uint64_t a_lo = static_cast<std::uint32_t>(a);
    std::uint64_t a_hi = a >> 32;
    std::uint64_t b_lo = static_cast<std::uint32_t>(b);
    std::uint64_t b_hi = b >> 32;
    std::uint64_t mid = a_hi * b_lo + ((a_lo * b_lo) >> 32);
    std::uint64_t mid2 = a_lo * b_hi + static_cast<std::uint32_t>(mid);
    return a_hi * b_hi + (mid >> 32) + (mid2 >> 32);
}

LBP3_NOINLINE inline std::uint64_t mulhi_s64(std::uint64_t a,
                                             std::uint64_t b) {
    std::uint64_t hi = mulhi_u64(a, b);
    if (static_cast<std::int64_t>(a) < 0) hi -= b;
    if (static_cast<std::int64_t>(b) < 0) hi -= a;
    return hi;
}

// Whole-vector bit shift (vsl/vsr): count is the low three bits
// of the last byte of the count vector, already extracted.
LBP3_NOINLINE inline std::array<std::uint32_t, 4> vector_shift_bits(
    const std::uint32_t (&lanes)[4], unsigned count, bool left) {
    std::array<std::uint32_t, 4> out = {0, 0, 0, 0};
    if (count == 0) {
        for (int lane = 0; lane < 4; ++lane) out[lane] = lanes[lane];
        return out;
    }
    for (int lane = 0; lane < 4; ++lane) {
        std::uint32_t carry = 0;
        if (left && lane < 3) carry = lanes[lane + 1] >> (32 - count);
        if (!left && lane > 0) carry = lanes[lane - 1] << (32 - count);
        out[lane] = left ? (lanes[lane] << count) | carry
                         : (lanes[lane] >> count) | carry;
    }
    return out;
}

// Big-endian guest loads and stores. The effective address is
// 32-bit: real code packs a begin/end pointer pair into one
// register and loads through it, so only the low 32 bits form
// the arena offset. Anything outside returns nothing and the
// caller traps.
LBP3_NOINLINE inline std::optional<std::uint64_t> guest_load(
    const GuestMemory& memory,
                                               std::uint64_t address,
                                               int bytes) {
    address &= 0xFFFFFFFFULL;
    if (address >= kRsxLocalBase) {
        return memory.local_load(static_cast<std::uint32_t>(address),
                                 bytes);
    }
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

LBP3_NOINLINE inline bool guest_store(GuestMemory& memory, std::uint64_t address,
                        std::uint64_t value, int bytes) {
    address &= 0xFFFFFFFFULL;
    if (address >= kRsxLocalBase) {
        return memory.local_store(static_cast<std::uint32_t>(address),
                                  value, bytes);
    }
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
LBP3_NOINLINE inline std::optional<std::array<std::uint32_t, 4>>
guest_load_vector(const GuestMemory& memory, std::uint64_t address) {
    address &= 0xFFFFFFFFULL & ~std::uint64_t{15};
    if (address >= kRsxLocalBase) {
        if (!memory.local_load(static_cast<std::uint32_t>(address), 16)) {
            return std::nullopt;
        }
    } else if (address > memory.capacity() ||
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

LBP3_NOINLINE inline bool guest_store_vector(
    GuestMemory& memory, std::uint64_t address,
    const std::uint32_t (&lanes)[4]) {
    address &= 0xFFFFFFFFULL & ~std::uint64_t{15};
    if (address >= kRsxLocalBase) {
        if (!memory.local_load(static_cast<std::uint32_t>(address), 16)) {
            return false;
        }
    } else if (address > memory.capacity() ||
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
