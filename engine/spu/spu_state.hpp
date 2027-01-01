#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace lbp3 {

// State one recompiled SPU program runs against. Registers hold
// lane bits, so load, store and move preserve NaN payloads
// exactly. Lane 0 is word element 0, at the lowest local-store
// address. Register 0 is the link register by convention.
struct SpuState {
    std::uint32_t reg[128][4] = {};
    std::uint32_t pc = 0;

    // Set by lifted code when it cannot continue: an instruction
    // the lifter did not know, or an address outside the local
    // store.
    bool trapped = false;
    std::uint32_t trap_address = 0;
    std::uint32_t trap_word = 0;
    const char* trap_reason = "";

    void trap(std::uint32_t address, std::uint32_t word) {
        trap_named(address, word, "instruction");
    }

    void trap_named(std::uint32_t address, std::uint32_t word,
                    const char* reason) {
        trapped = true;
        trap_address = address;
        trap_word = word;
        trap_reason = reason;
        pc = address;
    }
};

// Bounded local store. The real SPU store is 256 KB; the size is
// the caller's choice so tests can use a small one and the budget
// stays explicit. DMA and channels are not modelled yet.
class LocalStore {
public:
    explicit LocalStore(std::size_t capacity) : bytes_(capacity) {}

    std::size_t capacity() const { return bytes_.size(); }
    std::uint8_t* data(std::size_t offset) {
        return bytes_.data() + offset;
    }
    const std::uint8_t* data(std::size_t offset) const {
        return bytes_.data() + offset;
    }

private:
    std::vector<std::uint8_t> bytes_;
};

// Quadword local-store access for lifted SPU code. The effective
// address is aligned down to 16 bytes, as documented: the low
// four bits are ignored. Bounds are checked for the whole
// quadword first, so a failed access changes nothing.
inline std::optional<std::array<std::uint32_t, 4>>
spu_load_quadword(const LocalStore& store, std::uint32_t address) {
    address &= ~std::uint32_t{15};
    if (address > store.capacity() ||
        16 > store.capacity() - address) {
        return std::nullopt;
    }
    std::array<std::uint32_t, 4> lanes = {};
    const std::uint8_t* p = store.data(address);
    for (int lane = 0; lane < 4; ++lane) {
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            value = (value << 8) | p[4 * lane + i];
        }
        lanes[lane] = value;
    }
    return lanes;
}

inline bool spu_store_quadword(
    LocalStore& store, std::uint32_t address,
    const std::uint32_t (&lanes)[4]) {
    address &= ~std::uint32_t{15};
    if (address > store.capacity() ||
        16 > store.capacity() - address) {
        return false;
    }
    std::uint8_t* p = store.data(address);
    for (int lane = 0; lane < 4; ++lane) {
        std::uint32_t value = lanes[lane];
        for (int i = 3; i >= 0; --i) {
            p[4 * lane + i] = static_cast<std::uint8_t>(value & 0xFF);
            value >>= 8;
        }
    }
    return true;
}

} // namespace lbp3
