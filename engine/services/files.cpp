#include "services/files.hpp"

namespace lbp3 {

FileService::FileService(Platform& platform, Log& log, Counters& counters)
    : platform_(platform), log_(log), counters_(counters) {}

std::optional<std::string> FileService::map_path(const std::string& guest_path) {
    // Guest absolute paths live under the data root; relative paths too.
    std::string path = guest_path;
    if (!path.empty() && path.front() == '/') {
        path.erase(path.begin());
    }
    if (path.empty() || path.find("..") != std::string::npos) {
        log_.error("cellFs", "path_refused", guest_path + " reason=escapes_data_root");
        return std::nullopt;
    }
    return path;
}

std::optional<std::vector<std::uint8_t>> FileService::read(const std::string& guest_path) {
    const auto path = map_path(guest_path);
    if (!path) {
        ++counters_.service_refusals;
        return std::nullopt;
    }
    auto bytes = platform_.read_file(*path);
    if (!bytes) {
        ++counters_.service_refusals;
        log_.error("cellFs", "open_refused", guest_path + " reason=not_found");
        return std::nullopt;
    }
    counters_.bytes_loaded += bytes->size();
    log_.info("cellFs", "read", guest_path + " bytes=" + std::to_string(bytes->size()));
    return bytes;
}

bool FileService::write(const std::string& guest_path,
                        const std::vector<std::uint8_t>& bytes) {
    const auto path = map_path(guest_path);
    if (!path || !platform_.write_file(*path, bytes)) {
        ++counters_.service_refusals;
        log_.error("cellFs", "write_refused", guest_path);
        return false;
    }
    log_.info("cellFs", "write", guest_path + " bytes=" + std::to_string(bytes.size()));
    return true;
}

} // namespace lbp3
