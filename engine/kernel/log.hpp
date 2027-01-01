#pragma once

#include <string>
#include <vector>

namespace lbp3 {

// Structured log: every refusal names the service and the reason.
class Log {
public:
    void info(const std::string& component, const std::string& event,
              const std::string& detail = "");
    void warn(const std::string& component, const std::string& event,
              const std::string& detail = "");
    void error(const std::string& component, const std::string& event,
               const std::string& detail = "");

    const std::vector<std::string>& lines() const { return lines_; }
    bool contains(const std::string& needle) const;

private:
    void write(const char* level, const std::string& component,
               const std::string& event, const std::string& detail);
    std::vector<std::string> lines_;
};

} // namespace lbp3
