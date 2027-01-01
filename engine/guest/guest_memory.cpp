#include "guest/guest_memory.hpp"

namespace lbp3 {

GuestMemory::GuestMemory(std::size_t capacity_bytes) : storage_(capacity_bytes) {}

std::optional<std::size_t> GuestMemory::allocate(std::size_t size, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return std::nullopt;
    }
    const std::size_t aligned = (used_ + alignment - 1) & ~(alignment - 1);
    if (aligned > storage_.size() || size > storage_.size() - aligned) {
        return std::nullopt;
    }
    used_ = aligned + size;
    if (used_ > peak_) {
        peak_ = used_;
    }
    return aligned;
}

void GuestMemory::reset() { used_ = 0; }

} // namespace lbp3
