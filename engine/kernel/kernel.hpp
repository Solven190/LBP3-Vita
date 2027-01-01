#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>

#include "counters/counters.hpp"
#include "kernel/log.hpp"
#include "platform/platform.hpp"

namespace lbp3 {

// LV2-shaped services the recompiled game will call: threads, time, and a
// registry where a missing service is refused by name, never faked.
class Kernel {
public:
    Kernel(Platform& platform, Log& log, Counters& counters);

    // Threads
    bool spawn(const std::string& name, std::function<void()> work);
    void join_all();

    // Time
    std::uint64_t now_ms() { return platform_.now_ms(); }
    void sleep_ms(std::uint32_t ms) { platform_.sleep_ms(ms); }

    // Named services. Returns the handler result, or -1 when refused.
    void register_service(const std::string& name, std::function<int()> handler);
    int call_service(const std::string& name);

private:
    Platform& platform_;
    Log& log_;
    Counters& counters_;
    std::vector<std::thread> threads_;
    std::unordered_map<std::string, std::function<int()>> services_;
};

} // namespace lbp3
