#include "counters/counters.hpp"

#include <cstdio>

namespace lbp3 {

void Counters::record_frame(double ms) {
    ++frames;
    frame_ms_total += ms;
    if (ms > frame_ms_worst) {
        frame_ms_worst = ms;
    }
}

std::string Counters::summary() const {
    char buffer[256];
    const double average = frames ? frame_ms_total / static_cast<double>(frames) : 0.0;
    std::snprintf(buffer, sizeof(buffer),
                  "frames=%llu frame_ms_avg=%.3f frame_ms_worst=%.3f "
                  "guest_memory_peak=%zu bytes_loaded=%llu service_refusals=%llu",
                  static_cast<unsigned long long>(frames), average, frame_ms_worst,
                  guest_memory_peak, static_cast<unsigned long long>(bytes_loaded),
                  static_cast<unsigned long long>(service_refusals));
    return buffer;
}

} // namespace lbp3
