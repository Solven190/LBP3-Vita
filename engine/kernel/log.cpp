#include "kernel/log.hpp"

#include <cstdio>

namespace lbp3 {

void Log::write(const char* level, const std::string& component,
                const std::string& event, const std::string& detail) {
    std::string line = "level=";
    line += level;
    line += " component=" + component;
    line += " event=" + event;
    if (!detail.empty()) {
        line += " detail=\"" + detail + "\"";
    }
    lines_.push_back(line);
    std::fprintf(stderr, "%s\n", line.c_str());
}

void Log::info(const std::string& c, const std::string& e, const std::string& d) {
    write("info", c, e, d);
}
void Log::warn(const std::string& c, const std::string& e, const std::string& d) {
    write("warn", c, e, d);
}
void Log::error(const std::string& c, const std::string& e, const std::string& d) {
    write("error", c, e, d);
}

bool Log::contains(const std::string& needle) const {
    for (const std::string& line : lines_) {
        if (line.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace lbp3
