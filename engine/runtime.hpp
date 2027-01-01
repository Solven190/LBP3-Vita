#pragma once

#include <cstddef>

#include "counters/counters.hpp"
#include "guest/guest_memory.hpp"
#include "kernel/kernel.hpp"
#include "kernel/log.hpp"
#include "platform/platform.hpp"
#include "services/files.hpp"
#include "services/input.hpp"

namespace lbp3 {

// Wires the parts together. The recompiled game will enter through the
// same services the synthetic boot test uses.
struct Runtime {
    Runtime(Platform& platform_ref, std::size_t guest_capacity_bytes);

    Platform& platform;
    Log log;
    Counters counters;
    GuestMemory guest;
    Kernel kernel;
    FileService files;
    InputService input;
};

// Synthetic boot path: memory, files, a worker thread, time, input and a
// deliberately missing service. Returns 0 on a clean boot.
int run_boot(Runtime& runtime, const std::string& boot_file);

} // namespace lbp3
