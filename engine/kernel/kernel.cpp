#include "kernel/kernel.hpp"

namespace lbp3 {

Kernel::Kernel(Platform& platform, Log& log, Counters& counters)
    : platform_(platform), log_(log), counters_(counters) {}

bool Kernel::spawn(const std::string& name, std::function<void()> work) {
    try {
        threads_.emplace_back([this, name, work = std::move(work)] {
            log_.info("kernel", "thread_start", name);
            work();
            log_.info("kernel", "thread_exit", name);
        });
        return true;
    } catch (const std::exception& error) {
        log_.error("kernel", "thread_spawn_refused", name + ": " + error.what());
        return false;
    }
}

void Kernel::join_all() {
    for (std::thread& thread : threads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    threads_.clear();
}

void Kernel::register_service(const std::string& name,
                              std::function<std::int64_t()> handler) {
    services_[name] = std::move(handler);
}

std::int64_t Kernel::call_service(const std::string& name) {
    const auto found = services_.find(name);
    if (found == services_.end()) {
        ++counters_.service_refusals;
        log_.error("kernel", "service_refused", name + " reason=not_implemented");
        return -1;
    }
    return found->second();
}

void Kernel::register_guest_service(const std::string& name,
                                    GuestService handler) {
    guest_services_[name] = std::move(handler);
}

std::int64_t Kernel::call_service(const std::string& name,
                                  PpuState& state,
                                  GuestMemory& memory) {
    const auto found = guest_services_.find(name);
    if (found != guest_services_.end()) {
        return found->second(state, memory);
    }
    return call_service(name);
}

} // namespace lbp3
