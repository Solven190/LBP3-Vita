#include "services/boot_services.hpp"

#include <cstdint>
#include <cstring>
#include <string>

namespace lbp3::guest::services {
namespace {

// Documented LV2 error codes.
constexpr int kCellOk = 0;
constexpr int kCellEinval = static_cast<int>(0x80010002u);
constexpr int kCellEnomem = static_cast<int>(0x80010004u);

// PowerPC64 TLS ABI: the thread pointer r13 sits 0x7000 past the
// start of the thread control block.
constexpr std::uint64_t kTlsPointerBias = 0x7000;

// sys_initialize_tls(thread_id, tls_address, file_size,
// virtual_size). A zero address/size triple means the CRT asks for
// the executable PT_TLS template the loader registered. The block
// is allocated in guest memory, the template copied, the tail
// zeroed, and r13 set to the thread pointer.
int sys_initialize_tls(Kernel& kernel, PpuState& state,
                       GuestMemory& memory) {
    std::uint64_t address = state.gpr[4];
    std::uint64_t file_size = state.gpr[5];
    std::uint64_t virtual_size = state.gpr[6];
    if (address == 0 && file_size == 0 && virtual_size == 0) {
        address = kernel.tls_address();
        file_size = kernel.tls_file_size();
        virtual_size = kernel.tls_virtual_size();
    }
    if (virtual_size == 0 || file_size > virtual_size ||
        address > memory.capacity() ||
        file_size > memory.capacity() - address) {
        return kCellEinval;
    }
    const auto block = memory.allocate(
        static_cast<std::size_t>(virtual_size + kTlsPointerBias), 16);
    if (!block.has_value()) {
        return kCellEnomem;
    }
    std::uint8_t* dest = memory.data(*block);
    std::memset(dest, 0,
                static_cast<std::size_t>(virtual_size + kTlsPointerBias));
    std::memcpy(dest, memory.data(static_cast<std::size_t>(address)),
                static_cast<std::size_t>(file_size));
    state.gpr[13] = *block + kTlsPointerBias;
    return kCellOk;
}

// sys_lwmutex_create(sys_lwmutex_t* lwmutex,
//                    sys_lwmutex_attribute_t* attr)
// Attribute: u32 protocol, u32 recursive, char name[8].
// Protocols: 1 FIFO, 2 priority, 3 priority-inherit.
// Recursive: 0x10 not recursive, 0x20 recursive.
// Control block is 24 bytes, lock word first, created unlocked.
int sys_lwmutex_create(Kernel& kernel, PpuState& state,
                       GuestMemory& memory) {
    const std::uint64_t control = state.gpr[3];
    const std::uint64_t attr = state.gpr[4];
    const auto protocol = guest_load(memory, attr, 4);
    const auto recursive = guest_load(memory, attr + 4, 4);
    if (!protocol.has_value() || !recursive.has_value() ||
        *protocol < 1 || *protocol > 3 ||
        (*recursive != 0x10 && *recursive != 0x20) ||
        control > memory.capacity() ||
        24 > memory.capacity() - control) {
        return kCellEinval;
    }
    for (int i = 0; i < 24; i += 8) {
        guest_store(memory, control + static_cast<std::uint64_t>(i), 0, 8);
    }
    guest_store(memory, control + 8, *protocol | *recursive, 4);
    if (!kernel.register_lwmutex(
            control, {static_cast<std::uint32_t>(*protocol),
                      static_cast<std::uint32_t>(*recursive)})) {
        return kCellEinval;
    }
    return kCellOk;
}

} // namespace

void register_boot_services(Kernel& kernel) {
    kernel.register_guest_service(
        "sysPrxForUser:0x744680a2",
        [&kernel](PpuState& state, GuestMemory& memory) {
            return sys_initialize_tls(kernel, state, memory);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0x2f85c0ef",
        [&kernel](PpuState& state, GuestMemory& memory) {
            return sys_lwmutex_create(kernel, state, memory);
        });
}

void handle_syscall(Kernel& kernel, PpuState& state, GuestMemory& memory) {
    const std::uint64_t number = state.gpr[11];
    if (number == 352) {
        // sys_memory_get_user_memory_size(mem_info*): documented
        // {u32 total, u32 available}. This runtime reports its own
        // guest arena honestly instead of a console figure.
        const std::uint64_t out = state.gpr[3];
        const std::uint64_t total = memory.capacity();
        const std::uint64_t available =
            total - (memory.used() < total ? memory.used() : total);
        if (!guest_store(memory, out, total, 4) ||
            !guest_store(memory, out + 4, available, 4)) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 403) {
        // sys_tty_write(ch, buf, len, pwritelen): documented LV2
        // console output. The text goes to the runtime log; the
        // written length is reported through the out-pointer.
        const std::uint64_t buf = state.gpr[4];
        const std::uint64_t len = state.gpr[5];
        if (buf > memory.capacity() ||
            len > memory.capacity() - buf || len > 65536) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        std::string text(
            reinterpret_cast<const char*>(
                memory.data(static_cast<std::size_t>(buf))),
            static_cast<std::size_t>(len));
        kernel.info("tty", "write", text);
        if (state.gpr[6] != 0) {
            guest_store(memory, state.gpr[6], len, 4);
        }
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 988) {
        // Debug PPU exception-handler registration: documented
        // mask values 1, 2, 4, 8, 0x10 with a zero second
        // argument. No handler runs in this runtime; the mask is
        // recorded so the request is visible, not faked silently.
        const std::uint64_t mask = state.gpr[3];
        const bool valid = mask == 1 || mask == 2 || mask == 4 ||
                           mask == 8 || mask == 0x10;
        if (!valid || state.gpr[4] != 0) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        kernel.set_exception_handler_mask(mask);
        state.gpr[3] = kCellOk;
        return;
    }
    state.trap_named(state.pc, 0, "syscall");
}

} // namespace lbp3::guest::services
