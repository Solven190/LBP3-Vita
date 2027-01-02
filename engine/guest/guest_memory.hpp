#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace lbp3 {

// RSX local memory window, guest-addressable apart from the main
// arena. Base and size are the values cellGcmGetConfiguration
// reports; real boot code dereferences the base directly.
inline constexpr std::uint32_t kRsxLocalBase = 0xC0000000u;
inline constexpr std::uint32_t kRsxLocalSize = 0x0F900000u;

// The recompiled game's view of memory: one bounded arena, offsets only,
// plus the sparse RSX local memory window above. Services reach guest
// memory through this class, never directly.
class GuestMemory {
public:
    explicit GuestMemory(std::size_t capacity_bytes);

    // Returns the guest offset, or nothing when the arena is full.
    std::optional<std::size_t> allocate(std::size_t size, std::size_t alignment = 16);
    void reset();

    std::size_t capacity() const { return storage_.size(); }
    std::size_t used() const { return used_; }
    std::size_t peak() const { return peak_; }

    std::uint8_t* data(std::size_t offset) { return storage_.data() + offset; }
    const std::uint8_t* data(std::size_t offset) const { return storage_.data() + offset; }

    // RSX local window access, big-endian, whole access must lie
    // inside the window. Untouched pages read as zero and cost no
    // host memory until written.
    std::optional<std::uint64_t> local_load(std::uint32_t address,
                                            int bytes) const;
    bool local_store(std::uint32_t address, std::uint64_t value,
                     int bytes);

private:
    static constexpr std::uint32_t kPageSize = 4096;
    std::vector<std::uint8_t> storage_;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
    std::unordered_map<std::uint32_t,
                       std::array<std::uint8_t, kPageSize>>
        local_pages_;
};

} // namespace lbp3
