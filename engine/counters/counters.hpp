#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace lbp3 {

// Always compiled in. Performance claims come from these numbers.
struct Counters {
    std::uint64_t frames = 0;
    double frame_ms_total = 0.0;
    double frame_ms_worst = 0.0;
    std::size_t guest_memory_peak = 0;
    std::uint64_t bytes_loaded = 0;
    std::uint64_t service_refusals = 0;

    void record_frame(double ms);
    std::string summary() const;
};

} // namespace lbp3
