#include "services/boot_services.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>

namespace lbp3::guest::services {
namespace {

// Documented LV2 error codes.
constexpr int kCellOk = 0;
constexpr int kCellEinval = static_cast<int>(0x80010002u);
constexpr int kCellEnomem = static_cast<int>(0x80010004u);
constexpr int kCellEdeadlk = static_cast<int>(0x80010008u);
constexpr int kCellEperm = static_cast<int>(0x80010009u);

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

// sys_lwmutex_lock(sys_lwmutex_t* lwmutex, useconds_t timeout)
// Timeout zero is SYS_NO_TIMEOUT (wait forever). One guest
// thread runs in this runtime, so contention by another thread
// cannot occur yet: an unlocked mutex is acquired (lock word
// set, recursive count one), a recursive mutex already held is
// counted again, and a non-recursive mutex already held is the
// documented deadlock error instead of a hang no other thread
// could end. A control block sys_lwmutex_create never saw is
// registered from its attribute word when that word is valid,
// as a statically initialised mutex would carry it; an all-zero
// control block is the guest CRT's zero static initializer
// (observed: the guest locks one and aborts on error), taken
// as an unlocked recursive mutex (the CRT heap lock this
// sequence serves is re-entered by its holder: the guest locks
// it, unlocks a companion static mutex, and locks it again,
// aborting on error) and initialised in place.
int sys_lwmutex_lock(Kernel& kernel, PpuState& state,
                     GuestMemory& memory) {
    const std::uint64_t control = state.gpr[3];
    if (control > memory.capacity() ||
        24 > memory.capacity() - control) {
        return kCellEinval;
    }
    Kernel::LwMutex* mutex = kernel.find_lwmutex(control);
    if (mutex == nullptr) {
        const auto attribute = guest_load(memory, control + 8, 4);
        if (!attribute.has_value()) {
            return kCellEinval;
        }
        // The attribute word sys_lwmutex_create writes is
        // protocol | recursive, the two fields in separate
        // nibbles (protocol 1..3, recursive 0x10 or 0x20).
        const std::uint32_t word =
            static_cast<std::uint32_t>(*attribute);
        const std::uint32_t protocol = word & 0x0fu;
        const std::uint32_t recursive = word & 0x30u;
        if (word == 0 &&
            guest_load(memory, control, 4).value_or(1) == 0 &&
            guest_load(memory, control + 4, 4).value_or(1) == 0 &&
            guest_load(memory, control + 12, 4).value_or(1) == 0 &&
            guest_load(memory, control + 16, 4).value_or(1) == 0 &&
            guest_load(memory, control + 20, 4).value_or(1) == 0) {
            kernel.register_lwmutex(control, {2, 0x20});
            guest_store(memory, control + 8, 2 | 0x20, 4);
            mutex = kernel.find_lwmutex(control);
        } else if (word != (protocol | recursive) || protocol < 1 ||
            protocol > 3 ||
            (recursive != 0x10 && recursive != 0x20)) {
            // Name the refusal condition and the control words
            // it was judged on, so a layout mismatch is visible
            // in the log instead of a bare error code.
            char detail[160];
            std::snprintf(
                detail, sizeof(detail),
                "control=0x%llx words=%08llx %08llx %08llx "
                "%08llx %08llx %08llx",
                static_cast<unsigned long long>(control),
                static_cast<unsigned long long>(
                    guest_load(memory, control, 4).value_or(0)),
                static_cast<unsigned long long>(
                    guest_load(memory, control + 4, 4).value_or(0)),
                static_cast<unsigned long long>(word),
                static_cast<unsigned long long>(
                    guest_load(memory, control + 12, 4).value_or(0)),
                static_cast<unsigned long long>(
                    guest_load(memory, control + 16, 4).value_or(0)),
                static_cast<unsigned long long>(
                    guest_load(memory, control + 20, 4).value_or(0)));
            kernel.info("lwmutex", "lock_einval", detail);
            return kCellEinval;
        } else {
            kernel.register_lwmutex(control, {protocol, recursive});
            mutex = kernel.find_lwmutex(control);
        }
    }
    if (mutex->locked &&
        guest_load(memory, control, 4).value_or(1) == 0) {
        // The guest released the mutex inline through its lock
        // word between service calls; the control block is the
        // shared state, so reconcile the registry with it.
        mutex->locked = false;
        mutex->recursive_count = 0;
    }
    if (mutex->locked && mutex->recursive != 0x20) {
        return kCellEdeadlk;
    }
    mutex->locked = true;
    ++mutex->recursive_count;
    guest_store(memory, control, 1, 4);
    guest_store(memory, control + 12, mutex->recursive_count, 4);
    return kCellOk;
}

// sys_lwmutex_unlock(sys_lwmutex_t* lwmutex)
// Releases one hold: the recursive count drops, and at zero
// the lock word clears. Unlocking a mutex the calling thread
// does not hold is CELL_EPERM, named in the log with the
// control words. A control block never seen here whose lock
// word the guest set itself (an inline atomic acquire) is
// released and registered. One carrying the static
// initialiser pattern in its attribute words (0x10 or 0x20,
// the not-recursive/recursive values, with a clear lock word)
// is likewise a held static mutex the guest expects released
// -- observed: it unlocks such a control and aborts on error
// -- so it transitions to unlocked and registers. The guest
// repeats the lock/unlock pair, so the pattern reappearing on
// a registered, unheld control is a fresh inline hold and
// unlocks again; EPERM is for a control with no hold state.
int sys_lwmutex_unlock(Kernel& kernel, PpuState& state,
                       GuestMemory& memory) {
    const std::uint64_t control = state.gpr[3];
    if (control > memory.capacity() ||
        24 > memory.capacity() - control) {
        return kCellEinval;
    }
    Kernel::LwMutex* mutex = kernel.find_lwmutex(control);
    if (mutex == nullptr &&
        guest_load(memory, control, 4).value_or(0) != 0) {
        kernel.register_lwmutex(control, {2, 0x10, true, 1});
        mutex = kernel.find_lwmutex(control);
    }
    if (mutex != nullptr && !mutex->locked &&
        guest_load(memory, control, 4).value_or(0) != 0) {
        // Acquired inline through the lock word since the
        // registry last saw it; reconcile before releasing.
        mutex->locked = true;
        mutex->recursive_count = 1;
    }
    if (mutex == nullptr || !mutex->locked) {
        const std::uint64_t word4 =
            guest_load(memory, control + 4, 4).value_or(0);
        const std::uint64_t word8 =
            guest_load(memory, control + 8, 4).value_or(0);
        const auto attribute_value = [](std::uint64_t word) {
            return word == 0x10 || word == 0x20;
        };
        if (guest_load(memory, control, 4).value_or(1) == 0 &&
            attribute_value(word4) && attribute_value(word8)) {
            char detail[128];
            std::snprintf(
                detail, sizeof(detail),
                "control=0x%llx words=00000000 %08llx %08llx",
                static_cast<unsigned long long>(control),
                static_cast<unsigned long long>(word4),
                static_cast<unsigned long long>(word8));
            kernel.info("lwmutex", "unlock_static", detail);
            kernel.register_lwmutex(
                control,
                {2, static_cast<std::uint32_t>(word8), false, 0});
            return kCellOk;
        }
    }
    if (mutex == nullptr || !mutex->locked) {
        char detail[160];
        std::snprintf(
            detail, sizeof(detail),
            "control=0x%llx words=%08llx %08llx %08llx "
            "%08llx %08llx %08llx",
            static_cast<unsigned long long>(control),
            static_cast<unsigned long long>(
                guest_load(memory, control, 4).value_or(0)),
            static_cast<unsigned long long>(
                guest_load(memory, control + 4, 4).value_or(0)),
            static_cast<unsigned long long>(
                guest_load(memory, control + 8, 4).value_or(0)),
            static_cast<unsigned long long>(
                guest_load(memory, control + 12, 4).value_or(0)),
            static_cast<unsigned long long>(
                guest_load(memory, control + 16, 4).value_or(0)),
            static_cast<unsigned long long>(
                guest_load(memory, control + 20, 4).value_or(0)));
        kernel.info("lwmutex", "unlock_eperm", detail);
        return kCellEperm;
    }
    if (--mutex->recursive_count == 0) {
        mutex->locked = false;
        guest_store(memory, control, 0, 4);
    }
    guest_store(memory, control + 12, mutex->recursive_count, 4);
    return kCellOk;
}

// sys_time_get_system_time(): identified in the psdevwiki Fnids
// table (and by recomputing the documented NID hash). Documented
// as a microsecond clock, the same clock cellGcmGetLastFlipTime
// reports; the exact prototype and epoch are not documented
// publicly, and observed argument registers look like leftovers.
// The value is returned in r3 at full 64-bit width from the
// platform monotonic clock, so differences are meaningful even
// though the epoch is this runtime's own.
std::int64_t sys_time_get_system_time(Kernel& kernel) {
    return static_cast<std::int64_t>(kernel.now_us());
}

// sys_ppu_thread_get_id(thread_id*): identified in the psdevwiki
// Fnids table; writes the calling thread's id as a u32. This
// runtime runs one guest thread so far, with a fixed nonzero id.
std::int64_t sys_ppu_thread_get_id(PpuState& state,
                                   GuestMemory& memory) {
    const std::uint64_t out = state.gpr[3];
    if (out > memory.capacity() || 4 > memory.capacity() - out)
        return kCellEinval;
    guest_store(memory, out, 1, 4);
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
    kernel.register_guest_service(
        "sysPrxForUser:0x1573dc3f",
        [&kernel](PpuState& state, GuestMemory& memory) {
            return sys_lwmutex_lock(kernel, state, memory);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0x1bc200f4",
        [&kernel](PpuState& state, GuestMemory& memory) {
            return sys_lwmutex_unlock(kernel, state, memory);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0x350d454e",
        [](PpuState& state, GuestMemory& memory) {
            return sys_ppu_thread_get_id(state, memory);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0x8461e528",
        [&kernel](PpuState&, GuestMemory&) {
            return sys_time_get_system_time(kernel);
        });
}

void handle_syscall(Kernel& kernel, PpuState& state, GuestMemory& memory) {
    const std::uint64_t number = state.gpr[11];
    if (number == 147) {
        // sys_time_get_timebase_frequency(void): documented on
        // the PS3 Developer wiki LV2 syscall table; the PS3
        // timebase runs at 79.8 MHz.
        state.gpr[3] = 79800000ULL;
        return;
    }
    if (number == 90) {
        // sys_semaphore_create(sem*, attr, initial, max):
        // documented on the PS3 Developer wiki LV2 syscall table.
        // The id is written through the out-pointer as a u32.
        const std::uint64_t out = state.gpr[3];
        const auto initial =
            static_cast<std::int64_t>(state.gpr[5]);
        const auto maximum =
            static_cast<std::int64_t>(state.gpr[6]);
        if (out > memory.capacity() ||
            4 > memory.capacity() - out || initial < 0 ||
            maximum < initial) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        const std::uint32_t id =
            kernel.create_semaphore(initial, maximum);
        guest_store(memory, out, id, 4);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 144) {
        // sys_time_get_timezone(timezone*, summertime*): documented
        // on the PS3 Developer wiki LV2 syscall table. This runtime
        // reports UTC with no summertime, both as s32.
        const std::uint64_t tz_out = state.gpr[3];
        const std::uint64_t dst_out = state.gpr[4];
        if (tz_out > memory.capacity() ||
            4 > memory.capacity() - tz_out ||
            dst_out > memory.capacity() ||
            4 > memory.capacity() - dst_out) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        guest_store(memory, tz_out, 0, 4);
        guest_store(memory, dst_out, 0, 4);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 145) {
        // sys_time_get_current_time(sec*, nsec*): documented on
        // the PS3 Developer wiki LV2 syscall table. Both outputs
        // are 64-bit; the epoch is this runtime's monotonic clock,
        // consistent with sys_time_get_system_time.
        const std::uint64_t sec_out = state.gpr[3];
        const std::uint64_t nsec_out = state.gpr[4];
        if (sec_out > memory.capacity() ||
            8 > memory.capacity() - sec_out ||
            nsec_out > memory.capacity() ||
            8 > memory.capacity() - nsec_out) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        const std::uint64_t us = kernel.now_us();
        guest_store(memory, sec_out, us / 1000000ULL, 8);
        guest_store(memory, nsec_out, (us % 1000000ULL) * 1000ULL, 8);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 324) {
        // sys_memory_container_create(container*, size): the
        // PSL1GHT sys/memory.h prototype
        // sysMemContainerCreate(sys_mem_container_t*, size_t)
        // is lv2syscall2(324, container, size). A container of
        // the requested size is reserved in guest memory and
        // its id written through the out-pointer as a u32.
        const std::uint64_t out = state.gpr[3];
        const std::uint64_t size = state.gpr[4];
        if (size == 0 || out > memory.capacity() ||
            4 > memory.capacity() - out) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        const auto block = memory.allocate(
            static_cast<std::size_t>(size), 0x100000);
        if (!block.has_value()) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEnomem));
            return;
        }
        const std::uint32_t id =
            kernel.create_memory_container(*block, size);
        guest_store(memory, out, id, 4);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 348) {
        // sys_memory_allocate(size, flags, alloc_addr*): the
        // PSL1GHT sys/memory.h prototype sysMemoryAllocate(size_t,
        // u64, sys_mem_addr_t*) is lv2syscall3(348, ...). Flags
        // carry the page size (SYS_MEMORY_PAGE_SIZE_64K 0x200,
        // _1M 0x400) plus the documented access-right and
        // protection bits, as in syscall 350; the block is
        // reserved in guest memory at page alignment and its
        // address written through the out-pointer as a u32.
        const std::uint64_t size = state.gpr[3];
        const std::uint64_t flags = state.gpr[4];
        const std::uint64_t out = state.gpr[5];
        constexpr std::uint64_t kKnownFlags =
            0xfu | 0xf0u | 0x200u | 0x400u | 0x40000u | 0x80000u;
        const std::uint64_t alignment =
            (flags & 0x400u) ? 0x100000u : 0x10000u;
        if (size == 0 || (flags & ~kKnownFlags) != 0 ||
            out > memory.capacity() ||
            4 > memory.capacity() - out) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        const auto block = memory.allocate(
            static_cast<std::size_t>(size),
            static_cast<std::size_t>(alignment));
        if (!block.has_value()) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEnomem));
            return;
        }
        guest_store(memory, out, *block, 4);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 350) {
        // sys_memory_allocate_from_container(size, container,
        // flags, alloc_addr*): the PSL1GHT sys/memory.h
        // prototype sysMemAllocateFromContainer(size_t,
        // sys_mem_container_t, u64, sys_mem_addr_t*) is
        // lv2syscall4(350, ...). Flags carry the page size
        // (SYS_MEMORY_PAGE_SIZE_64K 0x200, _1M 0x400) plus the
        // documented access-right and protection bits; the
        // allocation is carved from the container at page
        // alignment and its address written as a u32.
        const std::uint64_t size = state.gpr[3];
        const auto container =
            static_cast<std::uint32_t>(state.gpr[4]);
        const std::uint64_t flags = state.gpr[5];
        const std::uint64_t out = state.gpr[6];
        constexpr std::uint64_t kKnownFlags =
            0xfu | 0xf0u | 0x200u | 0x400u | 0x40000u | 0x80000u;
        const std::uint64_t alignment =
            (flags & 0x400u) ? 0x100000u : 0x10000u;
        if (size == 0 || (flags & ~kKnownFlags) != 0 ||
            kernel.memory_container(container) == nullptr ||
            out > memory.capacity() ||
            4 > memory.capacity() - out) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        const auto address = kernel.allocate_from_container(
            container, size, alignment);
        if (!address.has_value()) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEnomem));
            return;
        }
        guest_store(memory, out, *address, 4);
        state.gpr[3] = kCellOk;
        return;
    }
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
