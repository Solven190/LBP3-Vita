#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace lbp3 {

// The recompiled game's view of memory: one bounded arena, offsets only.
// Services reach guest memory through this class, never directly.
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

private:
    std::vector<std::uint8_t> storage_;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
};

} // namespace lbp3
