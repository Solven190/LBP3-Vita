#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "counters/counters.hpp"
#include "kernel/log.hpp"
#include "platform/platform.hpp"

namespace lbp3 {

// cellFs-shaped file service. Guest paths map onto the data root;
// anything escaping it, or missing, is refused by name in the log.
class FileService {
public:
    FileService(Platform& platform, Log& log, Counters& counters);

    std::optional<std::vector<std::uint8_t>> read(const std::string& guest_path);
    bool write(const std::string& guest_path, const std::vector<std::uint8_t>& bytes);

private:
    std::optional<std::string> map_path(const std::string& guest_path);
    Platform& platform_;
    Log& log_;
    Counters& counters_;
};

} // namespace lbp3
