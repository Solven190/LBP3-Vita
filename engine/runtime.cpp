#include "runtime.hpp"

#include <atomic>
#include <cstring>

namespace lbp3 {

Runtime::Runtime(Platform& platform_ref, std::size_t guest_capacity_bytes)
    : platform(platform_ref),
      guest(guest_capacity_bytes),
      kernel(platform, log, counters),
      files(platform, log, counters),
      input(platform, log) {}

int run_boot(Runtime& runtime, const std::string& boot_file) {
    Log& log = runtime.log;
    const std::uint64_t start = runtime.kernel.now_ms();
    log.info("boot", "start", std::string("platform=") + runtime.platform.name());

    const auto heap = runtime.guest.allocate(1024 * 1024);
    if (!heap) {
        log.error("boot", "guest_memory_refused", "reason=arena_full");
        return 1;
    }
    log.info("boot", "guest_memory", "offset=" + std::to_string(*heap));

    const auto bytes = runtime.files.read(boot_file);
    if (!bytes) {
        log.error("boot", "boot_file_missing", boot_file);
        return 1;
    }
    if (bytes->size() > 1024 * 1024) {
        log.error("boot", "boot_file_too_large", boot_file);
        return 1;
    }
    std::memcpy(runtime.guest.data(*heap), bytes->data(), bytes->size());

    std::atomic<std::uint64_t> checksum{0};
    const bool spawned = runtime.kernel.spawn("boot-worker", [&] {
        std::uint64_t sum = 0;
        const std::uint8_t* data = runtime.guest.data(*heap);
        for (std::size_t i = 0; i < bytes->size(); ++i) {
            sum += data[i];
        }
        checksum.store(sum);
    });
    if (!spawned) {
        return 1;
    }
    runtime.kernel.join_all();
    log.info("boot", "worker_done", "checksum=" + std::to_string(checksum.load()));

    const PadState pad = runtime.input.poll();
    log.info("boot", "input", pad.connected ? "pad_connected" : "no_pad");

    // A service that does not exist yet must be refused by name, and the
    // boot must survive the refusal.
    runtime.kernel.call_service("cellNetCtlInit");

    runtime.counters.guest_memory_peak = runtime.guest.peak();
    runtime.counters.record_frame(
        static_cast<double>(runtime.kernel.now_ms() - start));
    log.info("counters", "summary", runtime.counters.summary());
    log.info("boot", "exit_clean");
    return 0;
}

} // namespace lbp3
