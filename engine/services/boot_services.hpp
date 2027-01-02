#pragma once

#include "guest/guest_memory.hpp"
#include "guest/ppu_state.hpp"
#include "kernel/kernel.hpp"

namespace lbp3::guest::services {

// First boot services, identified from documented public sources:
// sys_initialize_tls and sys_lwmutex_create in sysPrxForUser (NID is
// the first four little-endian bytes of SHA-1(name || 16-byte
// suffix)), and LV2 syscall 988, the debug PPU exception-handler
// registration documented on the PS3 Developer wiki.
void register_boot_services(Kernel& kernel);

// LV2 syscall entry: number in gpr[11], arguments in gpr[3..10],
// result in gpr[3]. Unknown numbers trap by name.
void handle_syscall(Kernel& kernel, PpuState& state, GuestMemory& memory);

} // namespace lbp3::guest::services
