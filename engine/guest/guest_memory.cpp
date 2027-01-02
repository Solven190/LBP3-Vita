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

namespace {

bool inside_local_window(std::uint32_t address, int bytes) {
    if (bytes <= 0 || address < kRsxLocalBase) {
        return false;
    }
    const std::uint32_t offset = address - kRsxLocalBase;
    return offset <= kRsxLocalSize &&
           static_cast<std::uint32_t>(bytes) <= kRsxLocalSize - offset;
}

} // namespace

std::optional<std::uint64_t> GuestMemory::local_load(
    std::uint32_t address, int bytes) const {
    if (!inside_local_window(address, bytes)) {
        return std::nullopt;
    }
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) {
        const std::uint32_t offset =
            address - kRsxLocalBase + static_cast<std::uint32_t>(i);
        const auto page = local_pages_.find(offset / kPageSize);
        const std::uint8_t byte =
            page == local_pages_.end() ? 0 : page->second[offset % kPageSize];
        value = (value << 8) | byte;
    }
    return value;
}

bool GuestMemory::local_store(std::uint32_t address, std::uint64_t value,
                              int bytes) {
    if (!inside_local_window(address, bytes)) {
        return false;
    }
    for (int i = bytes - 1; i >= 0; --i) {
        const std::uint32_t offset =
            address - kRsxLocalBase + static_cast<std::uint32_t>(i);
        auto& page = local_pages_[offset / kPageSize];
        page[offset % kPageSize] =
            static_cast<std::uint8_t>(value & 0xFF);
        value >>= 8;
    }
    return true;
}

} // namespace lbp3
