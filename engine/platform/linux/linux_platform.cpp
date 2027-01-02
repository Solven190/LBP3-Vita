#include "platform/linux/linux_platform.hpp"

#include <chrono>
#include <fstream>
#include <thread>

namespace lbp3 {

LinuxPlatform::LinuxPlatform(std::filesystem::path data_root)
    : root_(std::filesystem::weakly_canonical(
          std::filesystem::absolute(data_root))) {}

std::optional<std::filesystem::path> LinuxPlatform::resolve(const std::string& path) const {
    const std::filesystem::path joined = (root_ / path).lexically_normal();
    const std::string root = root_.string();
    const std::string full = joined.string();
    if (full != root && full.rfind(root + "/", 0) != 0) {
        return std::nullopt;
    }
    return joined;
}

std::optional<std::vector<std::uint8_t>> LinuxPlatform::read_file(const std::string& path) {
    const auto full = resolve(path);
    if (!full) {
        return std::nullopt;
    }
    std::ifstream in(*full, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                     std::istreambuf_iterator<char>());
}

bool LinuxPlatform::write_file(const std::string& path,
                               const std::vector<std::uint8_t>& bytes) {
    const auto full = resolve(path);
    if (!full) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(full->parent_path(), ec);
    std::ofstream out(*full, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

std::uint64_t LinuxPlatform::now_ms() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

std::uint64_t LinuxPlatform::now_us() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

void LinuxPlatform::sleep_ms(std::uint32_t ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

PadState LinuxPlatform::poll_pad() {
    // Headless Linux has no pad; report that honestly instead of faking one.
    return PadState{};
}

} // namespace lbp3
