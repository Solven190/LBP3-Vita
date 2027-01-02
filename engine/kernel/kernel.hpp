#pragma once

#include <cstdint>
#include <functional>
#include <optional>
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
    std::uint64_t now_us() { return platform_.now_us(); }
    void sleep_ms(std::uint32_t ms) { platform_.sleep_ms(ms); }

    // Named services. The result is a full guest register width:
    // most services return a 32-bit CELL code, but some (the
    // system-time clock) return a genuine 64-bit value in r3.
    // Returns the handler result, or -1 when refused.
    void register_service(const std::string& name,
                          std::function<std::int64_t()> handler);
    std::int64_t call_service(const std::string& name);

    // Guest services receive the calling thread state and guest
    // memory, so arguments in r3..r10 and out-parameters work.
    using GuestService =
        std::function<std::int64_t(PpuState&, GuestMemory&)>;
    void register_guest_service(const std::string& name,
                                GuestService handler);
    std::int64_t call_service(const std::string& name, PpuState& state,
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
        bool locked = false;
        std::uint32_t recursive_count = 0;
    };
    bool register_lwmutex(std::uint64_t address, LwMutex mutex) {
        lwmutexes_[address] = mutex;
        return true;
    }
    LwMutex* find_lwmutex(std::uint64_t address) {
        const auto it = lwmutexes_.find(address);
        return it == lwmutexes_.end() ? nullptr : &it->second;
    }
    std::size_t lwmutex_count() const { return lwmutexes_.size(); }

    // Memory containers (sys_memory_container_create): an id
    // naming a reserved guest-memory region of a fixed size,
    // from which later allocations are carved.
    struct MemoryContainer {
        std::uint64_t base = 0;
        std::uint64_t size = 0;
        std::uint64_t used = 0;
    };
    std::uint32_t create_memory_container(std::uint64_t base,
                                          std::uint64_t size) {
        const std::uint32_t id = next_container_id_++;
        memory_containers_[id] = {base, size};
        return id;
    }
    const MemoryContainer* memory_container(std::uint32_t id) const {
        const auto it = memory_containers_.find(id);
        return it == memory_containers_.end() ? nullptr : &it->second;
    }
    std::size_t memory_container_count() const {
        return memory_containers_.size();
    }
    // Carve size bytes at the given alignment from a container;
    // returns the guest address, or nothing when the container
    // is unknown or does not have room.
    std::optional<std::uint64_t> allocate_from_container(
        std::uint32_t id, std::uint64_t size,
        std::uint64_t alignment) {
        const auto it = memory_containers_.find(id);
        if (it == memory_containers_.end() || alignment == 0 ||
            (alignment & (alignment - 1)) != 0) {
            return std::nullopt;
        }
        MemoryContainer& container = it->second;
        // Align the guest address itself, not just the offset
        // inside the container.
        const std::uint64_t address =
            (container.base + container.used + alignment - 1) &
            ~(alignment - 1);
        const std::uint64_t offset = address - container.base;
        if (offset > container.size ||
            size > container.size - offset) {
            return std::nullopt;
        }
        container.used = offset + size;
        return container.base + offset;
    }

    // Semaphores (sys_semaphore_create): an id naming a counter
    // with initial and maximum values.
    struct Semaphore {
        std::int64_t value = 0;
        std::int64_t maximum = 0;
    };
    std::uint32_t create_semaphore(std::int64_t initial,
                                   std::int64_t maximum) {
        const std::uint32_t id = next_semaphore_id_++;
        semaphores_[id] = {initial, maximum};
        return id;
    }
    Semaphore* find_semaphore(std::uint32_t id) {
        const auto it = semaphores_.find(id);
        return it == semaphores_.end() ? nullptr : &it->second;
    }
    std::size_t semaphore_count() const { return semaphores_.size(); }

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
    std::unordered_map<std::string,
                       std::function<std::int64_t()>> services_;
    std::unordered_map<std::string, GuestService> guest_services_;
    std::uint64_t tls_address_ = 0;
    std::uint64_t tls_file_size_ = 0;
    std::uint64_t tls_virtual_size_ = 0;
    std::unordered_map<std::uint64_t, LwMutex> lwmutexes_;
    std::unordered_map<std::uint32_t, MemoryContainer>
        memory_containers_;
    std::uint32_t next_container_id_ = 1;
    std::unordered_map<std::uint32_t, Semaphore> semaphores_;
    std::uint32_t next_semaphore_id_ = 1;
    std::uint64_t exception_handler_mask_ = 0;
};

} // namespace lbp3
