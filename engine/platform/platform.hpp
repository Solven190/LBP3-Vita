#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lbp3 {

struct PadState {
    std::uint32_t buttons = 0;
    bool connected = false;
};

// The only boundary that touches host system APIs. Linux now, Vita later,
// selected at build time; no platform checks spread through the runtime.
class Platform {
public:
    virtual ~Platform() = default;

    // Paths are relative to the data root. Escaping it is refused.
    virtual std::optional<std::vector<std::uint8_t>> read_file(const std::string& path) = 0;
    virtual bool write_file(const std::string& path,
                            const std::vector<std::uint8_t>& bytes) = 0;
    virtual std::uint64_t now_ms() = 0;
    // Monotonic microseconds; platforms with a finer clock
    // override this instead of deriving it from milliseconds.
    virtual std::uint64_t now_us() { return now_ms() * 1000; }
    virtual void sleep_ms(std::uint32_t ms) = 0;
    virtual PadState poll_pad() = 0;
    virtual const char* name() const = 0;
};

} // namespace lbp3
