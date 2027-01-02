#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>

#include "counters/counters.hpp"
#include "guest/guest_memory.hpp"
#include "guest/ppu_state.hpp"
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

    // Guest services receive the calling thread state and guest
    // memory, so arguments in r3..r10 and out-parameters work.
    using GuestService = std::function<int(PpuState&, GuestMemory&)>;
    void register_guest_service(const std::string& name,
                                GuestService handler);
    int call_service(const std::string& name, PpuState& state,
                     GuestMemory& memory);

    // TLS template from the executable PT_TLS segment, set by the
    // loader; sys_initialize_tls copies it per thread.
    void set_tls_template(std::uint64_t address, std::uint64_t file_size,
                          std::uint64_t virtual_size) {
        tls_address_ = address;
        tls_file_size_ = file_size;
        tls_virtual_size_ = virtual_size;
    }
    std::uint64_t tls_address() const { return tls_address_; }
    std::uint64_t tls_file_size() const { return tls_file_size_; }
    std::uint64_t tls_virtual_size() const { return tls_virtual_size_; }

    // Lightweight mutex registry, keyed by guest control address.
    struct LwMutex {
        std::uint32_t protocol = 0;
        std::uint32_t recursive = 0;
    };
    bool register_lwmutex(std::uint64_t address, LwMutex mutex) {
        lwmutexes_[address] = mutex;
        return true;
    }
    std::size_t lwmutex_count() const { return lwmutexes_.size(); }

    void info(const std::string& component,
              const std::string& event, const std::string& detail) {
        log_.info(component, event, detail);
    }

    // Debug exception-handler mask recorded by syscall 988.
    void set_exception_handler_mask(std::uint64_t mask) {
        exception_handler_mask_ = mask;
    }
    std::uint64_t exception_handler_mask() const {
        return exception_handler_mask_;
    }

private:
    Platform& platform_;
    Log& log_;
    Counters& counters_;
    std::vector<std::thread> threads_;
    std::unordered_map<std::string, std::function<int()>> services_;
    std::unordered_map<std::string, GuestService> guest_services_;
    std::uint64_t tls_address_ = 0;
    std::uint64_t tls_file_size_ = 0;
    std::uint64_t tls_virtual_size_ = 0;
    std::unordered_map<std::uint64_t, LwMutex> lwmutexes_;
    std::uint64_t exception_handler_mask_ = 0;
};

} // namespace lbp3
