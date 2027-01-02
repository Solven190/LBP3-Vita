#pragma once

#include <filesystem>

#include "platform/platform.hpp"

namespace lbp3 {

class LinuxPlatform final : public Platform {
public:
    explicit LinuxPlatform(std::filesystem::path data_root);

    std::optional<std::vector<std::uint8_t>> read_file(const std::string& path) override;
    bool write_file(const std::string& path, const std::vector<std::uint8_t>& bytes) override;
    std::uint64_t now_ms() override;
    std::uint64_t now_us() override;
    void sleep_ms(std::uint32_t ms) override;
    PadState poll_pad() override;
    const char* name() const override { return "linux"; }

private:
    std::optional<std::filesystem::path> resolve(const std::string& path) const;
    std::filesystem::path root_;
};

} // namespace lbp3
