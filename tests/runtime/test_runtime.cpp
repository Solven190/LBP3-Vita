#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "platform/linux/linux_platform.hpp"
#include "runtime.hpp"

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const char* name) {
    ++checks;
    if (!condition) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", name);
    }
}

std::filesystem::path make_root() {
    const auto root = std::filesystem::temp_directory_path() / "lbp3-runtime-test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    std::ofstream boot(root / "boot.txt", std::ios::binary);
    boot << "synthetic boot data";
    return root;
}

} // namespace

int main() {
    const auto root = make_root();

    // Guest memory: allocation, alignment, full arena.
    {
        lbp3::GuestMemory guest(1024);
        const auto first = guest.allocate(100);
        check(first.has_value() && *first == 0, "guest first allocation");
        const auto second = guest.allocate(100, 256);
        check(second.has_value() && *second == 256, "guest alignment");
        check(!guest.allocate(4096).has_value(), "guest full arena refused");
        check(!guest.allocate(16, 3).has_value(), "guest bad alignment refused");
        guest.reset();
        check(guest.used() == 0 && guest.peak() == 356, "guest reset keeps peak");
    }

    lbp3::LinuxPlatform platform(root);
    lbp3::Runtime runtime(platform, 1024 * 1024);

    // Files: read, missing, escape, write round trip.
    {
        const auto bytes = runtime.files.read("/boot.txt");
        check(bytes.has_value() && bytes->size() == 19, "files read boot file");
        check(!runtime.files.read("missing.bin").has_value(), "files missing refused");
        check(runtime.log.contains("open_refused"), "files missing logged by name");
        check(!runtime.files.read("../outside.txt").has_value(), "files escape refused");
        check(runtime.files.write("save/slot.bin", {1, 2, 3}), "files write");
        const auto back = runtime.files.read("save/slot.bin");
        check(back.has_value() && back->size() == 3 && (*back)[2] == 3,
              "files write round trip");
    }

    // Threads and time.
    {
        std::atomic<int> value{0};
        check(runtime.kernel.spawn("unit-worker", [&] { value.store(42); }),
              "kernel spawn");
        runtime.kernel.join_all();
        check(value.load() == 42, "kernel thread result");
        const std::uint64_t before = runtime.kernel.now_ms();
        runtime.kernel.sleep_ms(5);
        check(runtime.kernel.now_ms() >= before, "kernel time monotonic");
    }

    // Services: registered runs, missing refused by name.
    {
        runtime.kernel.register_service("cellFsInit", [] { return 0; });
        check(runtime.kernel.call_service("cellFsInit") == 0, "service registered runs");
        check(runtime.kernel.call_service("cellAudioInit") == -1,
              "service missing refused");
        check(runtime.log.contains("cellAudioInit reason=not_implemented"),
              "service missing logged with reason");
    }

    // Input: headless Linux honestly reports no pad.
    {
        const lbp3::PadState pad = runtime.input.poll();
        check(!pad.connected && pad.buttons == 0, "input no pad reported");
    }

    // Counters.
    {
        lbp3::Counters counters;
        counters.record_frame(10.0);
        counters.record_frame(30.0);
        check(counters.frames == 2 && counters.frame_ms_worst == 30.0,
              "counters frames and worst");
        check(counters.summary().find("frame_ms_avg=20.000") != std::string::npos,
              "counters average");
    }

    // Synthetic boot: clean path, then missing boot file fails cleanly.
    {
        lbp3::LinuxPlatform boot_platform(root);
        lbp3::Runtime boot_runtime(boot_platform, 1024 * 1024);
        check(lbp3::run_boot(boot_runtime, "boot.txt") == 0, "boot clean");
        check(boot_runtime.log.contains("event=exit_clean"), "boot exit logged");
        check(boot_runtime.log.contains("cellNetCtlInit reason=not_implemented"),
              "boot missing service refused by name");
        check(boot_runtime.counters.bytes_loaded == 19, "boot bytes counted");

        lbp3::LinuxPlatform empty_platform(root / "empty");
        lbp3::Runtime empty_runtime(empty_platform, 1024 * 1024);
        check(lbp3::run_boot(empty_runtime, "boot.txt") == 1,
              "boot missing file fails cleanly");
        check(empty_runtime.log.contains("boot_file_missing"),
              "boot missing file logged");
    }

    std::filesystem::remove_all(root);
    std::printf("runtime tests: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
