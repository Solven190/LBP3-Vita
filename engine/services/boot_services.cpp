#include "services/boot_services.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace lbp3::guest::services {
namespace {

// Documented LV2 error codes.
constexpr int kCellOk = 0;
constexpr int kCellEinval = static_cast<int>(0x80010002u);
constexpr int kCellEnomem = static_cast<int>(0x80010004u);
constexpr int kCellEdeadlk = static_cast<int>(0x80010008u);
constexpr int kCellEperm = static_cast<int>(0x80010009u);
constexpr int kCellEnoent = static_cast<int>(0x80010006u);
constexpr int kCellEexist = static_cast<int>(0x80010014u);
constexpr int kCellEbadf = static_cast<int>(0x8001002au);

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
    if (out > memory.capacity() || 8 > memory.capacity() - out)
        return kCellEinval;
    guest_store(memory, out, state.thread_id, 8);
    return kCellOk;
}

// Reads a NUL-terminated guest path (at most 1024 bytes)
// and maps it under the data root the way cellFsOpen does:
// a leading slash is stripped and any parent-directory
// component escapes the root. Nothing on a null,
// unterminated, empty or escaping path.
std::optional<std::string> read_guest_path(GuestMemory& memory,
                                           std::uint64_t address) {
    if (address == 0 || address >= memory.capacity())
        return std::nullopt;
    std::string path;
    for (std::uint64_t i = 0; i < 1024; ++i) {
        const auto byte = guest_load(memory, address + i, 1);
        if (!byte.has_value())
            return std::nullopt;
        if (*byte == 0)
            break;
        path.push_back(static_cast<char>(*byte));
        if (i == 1023)
            return std::nullopt;
    }
    if (!path.empty() && path.front() == '/')
        path.erase(path.begin());
    if (path.empty() || path.find("..") != std::string::npos)
        return std::nullopt;
    return path;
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
        "sysPrxForUser:0x24a1ea07",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // sys_ppu_thread_create(thread_id*, entry, arg,
            // prio, stacksize, flags, name): identified by
            // recomputing the documented NID hash; prototype
            // documented on the PS3 Developer wiki LV2 table
            // (syscall 52). Entry is a function descriptor
            // {code, toc, env}. The thread is recorded pending
            // and run cooperatively by the host dispatcher
            // when the creating thread sleeps or waits.
            const std::uint64_t out = state.gpr[3];
            const std::uint64_t descriptor = state.gpr[4];
            const std::uint64_t stacksize = state.gpr[7];
            const auto code = guest_load(memory, descriptor, 4);
            const auto toc = guest_load(memory, descriptor + 4, 4);
            if (out > memory.capacity() ||
                8 > memory.capacity() - out || !code || !toc ||
                *code == 0 || *code >= memory.capacity() ||
                stacksize == 0) {
                return kCellEinval;
            }
            const auto stack = memory.allocate(
                static_cast<std::size_t>(stacksize), 16);
            if (!stack.has_value())
                return kCellEnomem;
            PpuState thread;
            thread.pc = *code;
            thread.gpr[2] = *toc;
            thread.gpr[3] = state.gpr[5];
            thread.gpr[1] = *stack + stacksize - 0x100;
            thread.lr = 0;
            // A created thread starts with its TLS block
            // initialised from the executable template, as the
            // main thread's CRT initialisation does.
            if (kernel.tls_virtual_size() != 0) {
                const int tls_result =
                    sys_initialize_tls(kernel, thread, memory);
                if (tls_result != kCellOk)
                    return tls_result;
            }
            const std::uint32_t id =
                kernel.create_guest_thread(thread);
            guest_store(memory, out, id, 8);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sysPrxForUser:0xaff080a4",
        [&kernel](PpuState& state, GuestMemory&) {
            // sys_ppu_thread_exit(errorcode): identified by
            // recomputing the documented NID hash; documented
            // on the LV2 table (syscall 41). Does not return:
            // the stub resumes at lr, so lr is cleared and the
            // exit code recorded for join.
            const std::uint64_t code = state.gpr[3];
            kernel.finish_guest_thread(state.thread_id, code);
            state.lr = 0;
            return static_cast<std::int64_t>(code);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0xc3476d0c",
        [&kernel](PpuState& state, GuestMemory&) {
            // sys_lwmutex_destroy(lwmutex): identified by
            // recomputing the documented NID hash. A locked
            // mutex is busy; an unknown one is einval.
            Kernel::LwMutex* mutex =
                kernel.find_lwmutex(state.gpr[3]);
            if (mutex == nullptr)
                return kCellEinval;
            if (mutex->locked)
                return static_cast<int>(0x8001000au);
            kernel.erase_lwmutex(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysmodule:0x5a59e258",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellSysmoduleIsLoaded(module_id): identified by
            // recomputing the documented NID hash. Ok only
            // when the module was loaded through LoadModule.
            return kernel.sysmodule_loaded(state.gpr[3])
                       ? kCellOk
                       : static_cast<int>(0x80012003u);
        });
    kernel.register_guest_service(
        "cellSysmodule:0x32267a31",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellSysmoduleLoadModule(module_id): identified
            // by recomputing the documented NID hash. Records
            // the module as loaded; its functions are served
            // by their own named services.
            kernel.load_sysmodule(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_net:0x139a9e9b",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // sys_net_initialize_network_ex(param): identified
            // by recomputing the documented NID hash. Records
            // the network stack as initialised; socket services
            // are served by their own named entries.
            if (state.gpr[3] >= memory.capacity())
                return kCellEinval;
            kernel.set_network_initialized();
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellNetCtl:0xbd5a59fc",
        [](PpuState&, GuestMemory&) {
            // cellNetCtlInit(): identified by recomputing the
            // documented NID hash. Network control starts;
            // state queries are served by their own entries.
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellNetCtl:0x8b3eba69",
        [](PpuState& state, GuestMemory& memory) {
            // cellNetCtlGetState(state*): identified by
            // recomputing the documented NID hash. State 3 is
            // IP obtained; socket services are served by
            // their own named entries.
            if (state.gpr[3] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[3])
                return kCellEinval;
            guest_store(memory, state.gpr[3], 3, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysmodule:0x63ff6ff9",
        [](PpuState&, GuestMemory&) {
            // cellSysmoduleInitialize(): identified by
            // recomputing the documented NID hash.
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellUserInfo:0xc55e338b",
        [](PpuState& state, GuestMemory& memory) {
            // cellUserInfoGetList(list, number, current):
            // identified by recomputing the documented NID
            // hash. One local user, current index 0.
            for (int i = 3; i <= 5; ++i) {
                if (state.gpr[i] > memory.capacity() ||
                    4 > memory.capacity() - state.gpr[i])
                    return kCellEinval;
            }
            guest_store(memory, state.gpr[3], 0, 4);
            guest_store(memory, state.gpr[4], 1, 4);
            guest_store(memory, state.gpr[5], 0, 4);
            return kCellOk;
        });
    for (const char* key :
         {"sceNpTrophy:0x39567781", "sceNpTrophy:0xa7fabf4d",
          "sceNpTrophy:0x3741ecc7",
          "sceNpTrophy:0x623cd2dc"}) {
        // sceNpTrophyInit / sceNpTrophyTerm: identified by
        // recomputing the documented NID hash.
        kernel.register_guest_service(
            key, [](PpuState&, GuestMemory&) { return kCellOk; });
    }
    kernel.register_guest_service(
        "sceNpTrophy:0xe3bf9a28",
        [](PpuState& state, GuestMemory& memory) {
            // sceNpTrophyCreateContext(context, comm_id,
            // comm_sign, options): identified by recomputing
            // the documented NID hash.
            if (state.gpr[3] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[3])
                return kCellEinval;
            guest_store(memory, state.gpr[3], 1, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNpTrophy:0x1c25470d",
        [](PpuState& state, GuestMemory& memory) {
            // sceNpTrophyCreateHandle(handle): identified by
            // recomputing the documented NID hash.
            if (state.gpr[3] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[3])
                return kCellEinval;
            guest_store(memory, state.gpr[3], 1, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGame:0xf52639ea",
        [](PpuState& state, GuestMemory& memory) {
            // cellGameBootCheck(type, attributes, dir_name):
            // identified by recomputing the documented NID
            // hash. Disc game, no attributes.
            if (state.gpr[3] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[3] ||
                state.gpr[4] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[4])
                return kCellEinval;
            guest_store(memory, state.gpr[3], 2, 4);
            guest_store(memory, state.gpr[4], 0, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGame:0x3a5d726a",
        [](PpuState& state, GuestMemory& memory) {
            // cellGameGetParamString(id, buffer, size):
            // identified by recomputing the documented NID
            // hash. No parameter value is known here, so an
            // empty string is written.
            if (state.gpr[5] == 0 ||
                state.gpr[4] > memory.capacity() ||
                state.gpr[5] > memory.capacity() - state.gpr[4])
                return kCellEinval;
            guest_store(memory, state.gpr[4], 0, 1);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGame:0xb7a45caf",
        [](PpuState& state, GuestMemory& memory) {
            // cellGameGetParamInt(id, value): identified by
            // recomputing the documented NID hash. No value is
            // known here, so zero is written.
            if (state.gpr[4] > memory.capacity() ||
                4 > memory.capacity() - state.gpr[4])
                return kCellEinval;
            guest_store(memory, state.gpr[4], 0, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGame:0x70acec67",
        [](PpuState& state, GuestMemory& memory) {
            // cellGameContentPermit(content_info_path,
            // usrdir_path): identified by recomputing the
            // documented NID hash. This runtime boots a
            // disc game (cellGameBootCheck reports disc
            // type 2), so the documented disc paths are
            // written, per the public ps3recomp cellGame
            // implementation (MIT, reference only): empty
            // paths sent the guest hunting for its data at
            // the filesystem root. File services map the
            // paths under the data root by name.
            const char* paths[2] = {"/dev_bdvd/PS3_GAME",
                                    "/dev_bdvd/PS3_GAME/USRDIR"};
            for (int i = 0; i < 2; ++i) {
                const std::uint64_t out = state.gpr[3 + i];
                const std::size_t length =
                    std::strlen(paths[i]) + 1;
                if (out == 0 || out > memory.capacity() ||
                    length > memory.capacity() - out)
                    return kCellEinval;
                for (std::size_t j = 0; j < length; ++j)
                    guest_store(memory, out + j,
                                static_cast<std::uint8_t>(
                                    paths[i][j]),
                                1);
            }
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGame:0xdb9819f3",
        [](PpuState& state, GuestMemory& memory) {
            // cellGameDataCheck(type, dir_name, size):
            // identified by recomputing the documented NID
            // hash. The converted data folder exists, so the
            // check reports ok; the size record is zeroed
            // when the caller provides one. Game types are
            // the documented small enumeration (disc is 2,
            // as cellGameBootCheck reports above).
            if (state.gpr[3] > 3 ||
                state.gpr[4] >= memory.capacity())
                return kCellEinval;
            if (state.gpr[5] != 0) {
                if (state.gpr[5] > memory.capacity() ||
                    12 > memory.capacity() - state.gpr[5])
                    return kCellEinval;
                for (int i = 0; i < 3; ++i)
                    guest_store(memory, state.gpr[5] + 4 * i,
                                0, 4);
            }
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x9d98afa0",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellSysutilRegisterCallback(slot, func, userdata):
            // identified by recomputing the documented NID hash.
            // Four callback slots are documented; the callback
            // descriptor and user data are recorded for the
            // system-event check. No event source exists yet.
            const std::uint64_t slot = state.gpr[3];
            if (slot >= 4 || state.gpr[4] == 0)
                return kCellEinval;
            kernel.register_sysutil_callback(slot, state.gpr[4],
                                             state.gpr[5]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x189a74da",
        [](PpuState&, GuestMemory&) {
            // cellSysutilCheckCallback(void): identified by
            // recomputing the documented NID hash. No system
            // event is pending in this runtime, so no callback
            // runs and the check returns ok.
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x1e7bff94",
        [](PpuState& state, GuestMemory& memory) {
            // cellSysCacheMount(param): identified by recomputing
            // the documented NID hash. The param block carries
            // cacheId[32] in and getCachePath out; mounting the
            // system cache partition reports the cleared result
            // and writes the cache path. A null param or an
            // unterminated cache id is the documented param
            // error family (negative).
            const std::uint64_t param = state.gpr[3];
            if (param == 0 || param > memory.capacity() ||
                32 > memory.capacity() - param)
                return kCellEinval;
            std::string cache_id;
            for (int i = 0; i < 32; ++i) {
                const auto byte =
                    guest_load(memory, param + i, 1);
                if (!byte.has_value())
                    return kCellEinval;
                if (*byte == 0)
                    break;
                cache_id.push_back(
                    static_cast<char>(*byte));
                if (i == 31)
                    return kCellEinval;
            }
            const std::string path =
                "/dev_hdd1/cache/" + cache_id;
            const std::uint64_t out = param + 32;
            if (out > memory.capacity() ||
                path.size() + 1 > memory.capacity() - out)
                return kCellEinval;
            for (std::size_t i = 0; i <= path.size(); ++i)
                guest_store(memory, out + i,
                            i < path.size()
                                ? static_cast<std::uint8_t>(
                                      path[i])
                                : std::uint8_t{0},
                            1);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x7de6dced",
        [](PpuState& state, GuestMemory& memory) {
            // cellFsStat(path, stat): identified by recomputing
            // the documented NID hash. The converted data
            // folder exists in this runtime, so the stat
            // record (48 bytes, mode first) reports a
            // directory with zero size and times.
            const std::uint64_t path = state.gpr[3];
            const std::uint64_t stat = state.gpr[4];
            if (path == 0 || path >= memory.capacity() ||
                stat > memory.capacity() ||
                48 > memory.capacity() - stat)
                return kCellEinval;
            for (int i = 0; i < 48; i += 8)
                guest_store(memory, stat + i, 0, 8);
            guest_store(memory, stat, 0x4000, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x718bf5f8",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsOpen(path, flags, fd, arg, size): identified
            // by recomputing the documented NID hash. The path
            // is read from guest memory, validated against
            // escaping the guest file root, and opened through
            // the platform data root; the descriptor is
            // registered in the kernel and written through the
            // out-pointer. A missing file is CELL_ENOENT
            // (0x80010006, public error table); a null or
            // unterminated path or fd pointer is CELL_EINVAL.
            const std::uint64_t path_addr = state.gpr[3];
            const std::uint64_t flags = state.gpr[4];
            const std::uint64_t fd_addr = state.gpr[5];
            if (path_addr == 0 || path_addr >= memory.capacity() ||
                fd_addr == 0 || fd_addr > memory.capacity() ||
                4 > memory.capacity() - fd_addr)
                return kCellEinval;
            std::string path;
            for (std::uint64_t i = 0; i < 1024; ++i) {
                const auto byte =
                    guest_load(memory, path_addr + i, 1);
                if (!byte.has_value())
                    return kCellEinval;
                if (*byte == 0)
                    break;
                path.push_back(static_cast<char>(*byte));
                if (i == 1023)
                    return kCellEinval;
            }
            if (path.empty())
                return kCellEinval;
            // Map the guest absolute path under the data root;
            // any parent-directory component escapes it.
            std::string relative = path;
            if (!relative.empty() && relative.front() == '/')
                relative.erase(relative.begin());
            if (relative.empty() ||
                relative.find("..") != std::string::npos)
                return kCellEinval;
            auto contents = kernel.read_guest_file(relative);
            if (!contents.has_value()) {
                char detail[64];
                std::snprintf(detail, sizeof(detail),
                              "flags=0x%llx path_len=%zu "
                              "result=enoent",
                              static_cast<unsigned long long>(flags),
                              path.size());
                kernel.info("cellFs", "open", detail);
                return kCellEnoent;
            }
            const std::uint32_t fd = kernel.register_guest_file(
                {relative, flags, std::move(*contents), 0});
            if (!guest_store(memory, fd_addr, fd, 4)) {
                kernel.erase_guest_file(fd);
                return kCellEinval;
            }
            char detail[64];
            std::snprintf(detail, sizeof(detail),
                          "flags=0x%llx path_len=%zu fd=%u",
                          static_cast<unsigned long long>(flags),
                          path.size(), fd);
            kernel.info("cellFs", "open", detail);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x40e895d3",
        [](PpuState& state, GuestMemory& memory) {
            // cellSysutilGetSystemParamInt(id, value):
            // identified by recomputing the documented NID
            // hash. Id 0x111 is the system language
            // (CELL_SYSUTIL_SYSTEMPARAM_ID_LANG); this runtime
            // reports English (US), documented value 1. An
            // unknown id or null out-pointer is CELL_EINVAL;
            // no other id is claimed until documented.
            const std::uint64_t id = state.gpr[3];
            const std::uint64_t value = state.gpr[4];
            if (value == 0 || value > memory.capacity() ||
                4 > memory.capacity() - value)
                return kCellEinval;
            if (id != 0x111)
                return kCellEinval;
            if (!guest_store(memory, value, 1, 4))
                return kCellEinval;
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x887572d5",
        [](PpuState& state, GuestMemory& memory) {
            // cellVideoOutGetState(videoOut, deviceIndex,
            // state): identified by recomputing the documented
            // NID hash. The 16-byte state record {state,
            // colorSpace, reserved[6], displayMode
            // {resolutionId, scanMode, conversion, aspect,
            // reserved[2], refreshRates u16 big-endian}} and
            // its values follow the public ps3recomp
            // cellVideoOut header/implementation (MIT,
            // reference only): the primary output is enabled
            // (0) in RGB (1) at 720p (resolution id 2),
            // progressive (1), 16:9 (2), 59.94 Hz refresh bit
            // 0x0001; the secondary output is disabled (1).
            // A null/out-of-range state pointer or an output
            // other than primary/secondary is CELL_EINVAL.
            const std::uint64_t video_out = state.gpr[3];
            const std::uint64_t record = state.gpr[5];
            if (record == 0 || record > memory.capacity() ||
                16 > memory.capacity() - record)
                return kCellEinval;
            if (video_out > 1)
                return kCellEinval;
            for (int i = 0; i < 16; ++i)
                guest_store(memory, record + i, 0, 1);
            if (video_out == 1) {
                guest_store(memory, record, 1, 1);
                return kCellOk;
            }
            guest_store(memory, record + 1, 1, 1);   // RGB
            guest_store(memory, record + 8, 2, 1);   // 720p
            guest_store(memory, record + 9, 1, 1);   // progressive
            guest_store(memory, record + 11, 2, 1);  // 16:9
            guest_store(memory, record + 14, 0x0001, 2);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0xe558748d",
        [](PpuState& state, GuestMemory& memory) {
            // cellVideoOutGetResolution(resolutionId,
            // resolution): identified by recomputing the
            // documented NID hash. The record {width u16,
            // height u16} big-endian and the id table follow
            // the public ps3recomp cellVideoOut
            // header/implementation (MIT, reference only).
            // An unknown id or null/out-of-range pointer is
            // CELL_EINVAL; no default size is claimed.
            const std::uint64_t record = state.gpr[4];
            if (record == 0 || record > memory.capacity() ||
                4 > memory.capacity() - record)
                return kCellEinval;
            std::uint64_t width = 0;
            std::uint64_t height = 0;
            switch (state.gpr[3]) {
            case 1: width = 1920; height = 1080; break;
            case 2: width = 1280; height = 720; break;
            case 4: width = 720; height = 480; break;
            case 5: width = 720; height = 576; break;
            case 10: width = 1600; height = 1080; break;
            case 11: width = 1440; height = 1080; break;
            case 12: width = 1280; height = 1080; break;
            case 13: width = 960; height = 1080; break;
            default: return kCellEinval;
            }
            guest_store(memory, record, width, 2);
            guest_store(memory, record + 2, height, 2);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x0bae8772",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellVideoOutConfigure(videoOut, config, option,
            // waitForEvent): identified by recomputing the
            // documented NID hash. The 16-byte config record
            // {resolutionId, format, aspect, reserved[9],
            // pitch u32 big-endian} follows the public
            // ps3recomp cellVideoOut header/implementation
            // (MIT, reference only): only the primary output
            // is configurable and the values are recorded in
            // the kernel; no display hardware is claimed. A
            // null/out-of-range config or a non-primary
            // output is CELL_EINVAL.
            const std::uint64_t config = state.gpr[4];
            if (state.gpr[3] != 0 || config == 0 ||
                config > memory.capacity() ||
                16 > memory.capacity() - config)
                return kCellEinval;
            kernel.set_video_out_config(
                {guest_load(memory, config, 1).value_or(0),
                 guest_load(memory, config + 1, 1).value_or(0),
                 guest_load(memory, config + 2, 1).value_or(0),
                 guest_load(memory, config + 12, 4).value_or(0)});
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x15bae46b",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // _cellGcmInitBody(context, cmdSize, ioSize,
            // ioAddress): public NID table; signature and the
            // context record {begin, end, current, callback}
            // from the public PSL1GHT gcm header. The record
            // is allocated in guest memory, its command buffer
            // spans cmdSize bytes at ioAddress inside the
            // ioSize IO region, and its address is written
            // through the out-pointer. Setup state is recorded
            // in the kernel; no RSX rendering is claimed.
            const std::uint64_t context_addr = state.gpr[3];
            const std::uint64_t cmd_size = state.gpr[4];
            const std::uint64_t io_size = state.gpr[5];
            const std::uint64_t io_address = state.gpr[6];
            char detail[128];
            std::snprintf(detail, sizeof(detail),
                          "cmd=0x%llx io=0x%llx io_addr=0x%llx",
                          static_cast<unsigned long long>(cmd_size),
                          static_cast<unsigned long long>(io_size),
                          static_cast<unsigned long long>(io_address));
            kernel.info("cellGcmSys", "init_body", detail);
            if (context_addr == 0 ||
                context_addr > memory.capacity() ||
                4 > memory.capacity() - context_addr ||
                cmd_size == 0 || io_size < cmd_size ||
                io_address == 0 ||
                io_address > memory.capacity() ||
                cmd_size > memory.capacity() - io_address)
                return kCellEinval;
            const auto record = memory.allocate(16, 16);
            if (!record.has_value())
                return kCellEnomem;
            guest_store(memory, *record, io_address, 4);
            guest_store(memory, *record + 4,
                        io_address + cmd_size, 4);
            guest_store(memory, *record + 8, io_address, 4);
            guest_store(memory, *record + 12, 0, 4);
            if (!guest_store(memory, context_addr, *record, 4))
                return kCellEinval;
            kernel.set_gcm_context({*record, io_address, cmd_size,
                                    io_address, io_size});
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x055bd74d",
        [](PpuState& state, GuestMemory&) {
            // cellGcmGetTiledPitchSize(size): identified by
            // recomputing the documented NID hash. Returns by
            // value the smallest valid tiled pitch >= size
            // from the public ps3recomp cellGcmSys table
            // (MIT, reference only); 0 for size 0 or above
            // the largest pitch, as documented there.
            static constexpr std::uint64_t kPitches[] = {
                0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700,
                0x0800, 0x0A00, 0x0C00, 0x0D00, 0x0E00, 0x1000,
                0x1400, 0x1800, 0x1A00, 0x1C00, 0x2000, 0x2800,
                0x3000, 0x3400, 0x3800, 0x4000, 0x5000, 0x6000,
                0x6800, 0x7000, 0x8000, 0xA000, 0xC000, 0xD000,
                0xE000, 0x10000};
            const std::uint64_t size = state.gpr[3] & 0xFFFFFFFFu;
            if (size == 0)
                return 0;
            for (const std::uint64_t pitch : kPitches) {
                if (pitch >= size)
                    return static_cast<int>(pitch);
            }
            return 0;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x4ae8d215",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGcmSetFlipMode(mode): identified by
            // recomputing the documented NID hash. Void
            // return; the mode is recorded in the kernel.
            // No flip/present behaviour is claimed yet.
            kernel.set_gcm_flip_mode(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0xe315a0b2",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellGcmGetConfiguration(config): identified by
            // recomputing the documented NID hash. The
            // record {localAddress, ioAddress, localSize,
            // ioSize, memoryFrequency, coreFrequency} u32
            // big-endian and its values (local base
            // 0xC0000000, local size 0x0F900000, 650/500 MHz)
            // follow the public ps3recomp cellGcmSys
            // implementation (MIT, reference only); the IO
            // span is the one recorded by _cellGcmInitBody.
            // A null/out-of-range config is CELL_EINVAL.
            const std::uint64_t config = state.gpr[3];
            if (config == 0 || config > memory.capacity() ||
                24 > memory.capacity() - config)
                return kCellEinval;
            std::uint64_t io_address = 0;
            std::uint64_t io_size = 0;
            if (kernel.gcm_context().has_value()) {
                io_address = kernel.gcm_context()->io_address;
                io_size = kernel.gcm_context()->io_size;
            }
            guest_store(memory, config, 0xC0000000u, 4);
            guest_store(memory, config + 4, io_address, 4);
            guest_store(memory, config + 8, 0x0F900000u, 4);
            guest_store(memory, config + 12, io_size, 4);
            guest_store(memory, config + 16, 650000000u, 4);
            guest_store(memory, config + 20, 500000000u, 4);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x21ac3697",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellGcmAddressToOffset(address, offset):
            // identified by recomputing the documented NID
            // hash. Documented conversions from the public
            // ps3recomp cellGcmSys implementation (MIT,
            // reference only): RSX local memory (base
            // 0xC0000000, size 0x0F900000) converts to
            // address-base and the IO region recorded by
            // _cellGcmInitBody to address-ioAddress, written
            // big-endian through the out-pointer. Anything
            // else is CELL_EINVAL: no IO mapping/auto-map
            // model is claimed yet.
            const std::uint64_t address =
                state.gpr[3] & 0xFFFFFFFFu;
            const std::uint64_t offset = state.gpr[4];
            if (offset == 0 || offset > memory.capacity() ||
                4 > memory.capacity() - offset)
                return kCellEinval;
            if (address >= 0xC0000000u &&
                address < 0xC0000000u + 0x0F900000u) {
                guest_store(memory, offset,
                            address - 0xC0000000u, 4);
                return kCellOk;
            }
            if (kernel.gcm_context().has_value()) {
                const std::uint64_t io_address =
                    kernel.gcm_context()->io_address;
                const std::uint64_t io_size =
                    kernel.gcm_context()->io_size;
                if (io_address != 0 && address >= io_address &&
                    address < io_address + io_size) {
                    guest_store(memory, offset,
                                address - io_address, 4);
                    return kCellOk;
                }
            }
            return kCellEinval;
        });
    kernel.register_guest_service(
        "cellGcmSys:0xd0b1d189",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGcmSetTile(index, location, offset, size,
            // pitch, comp, base, bank): identified by
            // recomputing the documented NID hash. Bounds
            // (index < 15) and recorded state follow the
            // public ps3recomp cellGcmSys implementation
            // (MIT, reference only); no tile hardware or
            // rendering is claimed yet.
            if (state.gpr[3] >= 15)
                return kCellEinval;
            kernel.set_gcm_tile(
                state.gpr[3],
                {state.gpr[4], state.gpr[5], state.gpr[6],
                 state.gpr[7], state.gpr[8], state.gpr[9],
                 state.gpr[10]});
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0xa53d12ae",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGcmSetDisplayBuffer(id, offset, pitch,
            // width, height): identified by recomputing the
            // documented NID hash. Bounds (id < 8) and
            // recorded state follow the public ps3recomp
            // cellGcmSys implementation (MIT, reference
            // only); no scanout/present is claimed yet.
            if (state.gpr[3] >= 8)
                return kCellEinval;
            kernel.set_gcm_display_buffer(
                state.gpr[3],
                {state.gpr[4], state.gpr[5], state.gpr[6],
                 state.gpr[7]});
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0xf80196c1",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellGcmGetLabelAddress(index): identified by
            // recomputing the documented NID hash. Returns a
            // guest address into a 256-label window, 16-byte
            // spaced, per the public ps3recomp cellGcmSys
            // implementation (MIT, reference only); the
            // window lives in guest memory so the title can
            // poll and write labels. No RSX label writes are
            // claimed yet.
            if (kernel.gcm_label_base() == 0) {
                const auto base = memory.allocate(256 * 16, 16);
                if (!base.has_value())
                    return static_cast<std::int64_t>(kCellEinval);
                kernel.set_gcm_label_base(*base);
            }
            return static_cast<std::int64_t>(
                kernel.gcm_label_base() +
                (state.gpr[3] & 0xFF) * 16);
        });
    kernel.register_guest_service(
        "cellGcmSys:0xa91b0402",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGcmSetVBlankHandler(handler): identified
            // by recomputing the documented NID hash. Void;
            // the handler descriptor is recorded. No vblank
            // delivery is claimed yet.
            kernel.set_gcm_vblank_handler(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x51c9d62b",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGcmSetDebugOutputLevel(level): identified
            // by recomputing the documented NID hash. Void;
            // the level is recorded.
            kernel.set_gcm_debug_level(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNp2:0x41251f74",
        [&kernel](PpuState&, GuestMemory&) {
            // sceNp2Init(poolSize, pool): identified by
            // recomputing the documented NID hash; NP init
            // for libsceNp2 titles per the public ps3recomp
            // sceNp implementation (MIT, reference only).
            // Recorded only; no online/sign-in claimed.
            kernel.set_np_initialized(true);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNp:0xe7dcd3b4",
        [&kernel](PpuState& state, GuestMemory&) {
            // sceNpManagerRegisterCallback(callback, arg):
            // identified by recomputing the documented NID
            // hash; recorded per the public ps3recomp sceNp
            // implementation (MIT, reference only). No
            // callback delivery is claimed yet.
            kernel.set_np_manager_callback(state.gpr[3],
                                           state.gpr[4]);
            return kCellOk;
        });

    for (const char* key :
         {"sysPrxForUser:0x2c847572",
          "sysPrxForUser:0x96328741"}) {
        kernel.register_guest_service(
            key, [&kernel](PpuState& state, GuestMemory& memory) {
                // _sys_process_atexitspawn /
                // _sys_process_at_Exitspawn(handler):
                // identified by recomputing the documented
                // NID hash. The handler descriptor is
                // recorded; no exit delivery runs yet. A
                // null or out-of-range handler is einval.
                if (state.gpr[3] == 0 ||
                    state.gpr[3] >= memory.capacity())
                    return kCellEinval;
                kernel.register_atexit_handler(state.gpr[3]);
                return kCellOk;
            });
    }
    kernel.register_guest_service(
        "cellGame:0xb0a1f8c6",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellGameContentErrorDialog(type,
            // errNeedSizeKB, dirName): identified by
            // recomputing the documented NID hash;
            // signature from the public ps3recomp cellGame
            // header (MIT, reference only). The request is
            // recorded and ok returned; no dialog is shown
            // yet, and a null dirName is accepted.
            kernel.record_content_error_dialog(state.gpr[3]);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0xb1840b53",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsSdataOpen(path, flags, fd, arg, size):
            // identified by recomputing the documented NID
            // hash; same shape as cellFsOpen and read-only
            // only. The file is opened through the data
            // root like cellFsOpen; no SDATA unpacking is
            // claimed yet, so a packed file would be served
            // as stored. Missing is CELL_ENOENT.
            const std::uint64_t fd_addr = state.gpr[5];
            if (state.gpr[4] != 0 || fd_addr == 0 ||
                fd_addr > memory.capacity() ||
                4 > memory.capacity() - fd_addr)
                return kCellEinval;
            const auto path =
                read_guest_path(memory, state.gpr[3]);
            if (!path.has_value())
                return kCellEinval;
            auto contents = kernel.read_guest_file(*path);
            if (!contents.has_value())
                return kCellEnoent;
            const std::uint32_t fd = kernel.register_guest_file(
                {*path, state.gpr[4], std::move(*contents), 0});
            if (!guest_store(memory, fd_addr, fd, 4)) {
                kernel.erase_guest_file(fd);
                return kCellEinval;
            }
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x2cb51f0d",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellFsClose(fd): identified by recomputing
            // the documented NID hash. An unknown
            // descriptor is CELL_EBADF.
            if (!kernel.erase_guest_file(
                    static_cast<std::uint32_t>(state.gpr[3])))
                return kCellEbadf;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0xa397d042",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsLseek(fd, offset, whence, pos): identified
            // by recomputing the documented NID hash. Whence
            // 0/1/2 is set/current/end; the new position is
            // written as u64 when pos is given. Unknown
            // descriptor is CELL_EBADF, a negative resulting
            // position or bad whence is CELL_EINVAL.
            auto* file = kernel.find_guest_file(
                static_cast<std::uint32_t>(state.gpr[3]));
            if (!file) return kCellEbadf;
            const auto offset =
                static_cast<std::int64_t>(state.gpr[4]);
            std::int64_t base = 0;
            if (state.gpr[5] == 0) base = 0;
            else if (state.gpr[5] == 1)
                base = static_cast<std::int64_t>(file->offset);
            else if (state.gpr[5] == 2)
                base = static_cast<std::int64_t>(
                    file->contents.size());
            else return kCellEinval;
            const std::int64_t pos = base + offset;
            if (pos < 0) return kCellEinval;
            file->offset = static_cast<std::uint64_t>(pos);
            if (state.gpr[6] != 0 &&
                !guest_store(memory, state.gpr[6],
                             static_cast<std::uint64_t>(pos), 8))
                return kCellEinval;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x4d5ff8e2",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsRead(fd, buf, nbytes, nread): identified
            // by recomputing the documented NID hash. Copies
            // at most the remaining bytes, advances the file
            // offset, writes nread as u64 when given.
            // Unknown descriptor is CELL_EBADF.
            auto* file = kernel.find_guest_file(
                static_cast<std::uint32_t>(state.gpr[3]));
            if (!file) return kCellEbadf;
            const std::uint64_t buf = state.gpr[4];
            const std::uint64_t want = state.gpr[5];
            const std::uint64_t avail =
                file->offset < file->contents.size()
                    ? file->contents.size() - file->offset
                    : 0;
            const std::uint64_t n = want < avail ? want : avail;
            if (n > 0) {
                if (buf == 0 || buf > memory.capacity() ||
                    n > memory.capacity() - buf)
                    return kCellEinval;
                std::memcpy(
                    memory.data(static_cast<std::size_t>(buf)),
                    file->contents.data() +
                        static_cast<std::size_t>(file->offset),
                    static_cast<std::size_t>(n));
            }
            file->offset += n;
            if (state.gpr[6] != 0 &&
                !guest_store(memory, state.gpr[6], n, 8))
                return kCellEinval;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNp:0xad218faf",
        [](PpuState& state, GuestMemory& memory) {
            // sceNpDrmIsAvailable(klicensee, path):
            // identified by recomputing the documented NID
            // hash; signature from the public ps3recomp
            // sceNp header (MIT, reference only), where
            // availability is ok for the title's own data.
            // The licence bytes are never read or recorded
            // and no decryption is claimed. Null or
            // out-of-range arguments are einval.
            if (state.gpr[3] == 0 ||
                state.gpr[3] > memory.capacity() ||
                16 > memory.capacity() - state.gpr[3] ||
                state.gpr[4] == 0 ||
                state.gpr[4] >= memory.capacity())
                return kCellEinval;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0xba901fe6",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsMkdir(path, mode): identified by
            // recomputing the documented NID hash;
            // signature from the public ps3recomp cellFs
            // header (MIT, reference only). The directory
            // is recorded for this session; creating it
            // again is CELL_EEXIST. Parent existence and
            // host persistence are not modelled yet.
            const auto path =
                read_guest_path(memory, state.gpr[3]);
            if (!path.has_value())
                return kCellEinval;
            if (!kernel.create_guest_directory(*path))
                return kCellEexist;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x3f61245c",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsOpendir(path, fd): identified by
            // recomputing the documented NID hash;
            // signature from the public ps3recomp cellFs
            // header (MIT, reference only). A directory
            // created this session opens and yields a
            // handle; anything else is CELL_ENOENT until
            // the data folder's own directories are
            // modelled.
            const std::uint64_t fd_addr = state.gpr[4];
            if (fd_addr == 0 || fd_addr > memory.capacity() ||
                4 > memory.capacity() - fd_addr)
                return kCellEinval;
            const auto path =
                read_guest_path(memory, state.gpr[3]);
            if (!path.has_value())
                return kCellEinval;
            if (!kernel.guest_directory_exists(*path))
                return kCellEnoent;
            const std::uint32_t fd =
                kernel.register_guest_directory_handle(*path);
            if (!guest_store(memory, fd_addr, fd, 4)) {
                kernel.erase_guest_directory_handle(fd);
                return kCellEinval;
            }
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0x5c74903d",
        [&kernel](PpuState& state, GuestMemory& memory) {
            // cellFsReaddir(fd, entry, nread): identified
            // by recomputing the documented NID hash;
            // signature from the public ps3recomp cellFs
            // header (MIT, reference only). A session
            // directory is empty, so nread is written as
            // zero (u64); an unknown handle is CELL_EBADF.
            if (!kernel.guest_directory_handle_exists(
                    static_cast<std::uint32_t>(state.gpr[3])))
                return kCellEbadf;
            if (state.gpr[5] == 0 ||
                state.gpr[5] > memory.capacity() ||
                8 > memory.capacity() - state.gpr[5])
                return kCellEinval;
            guest_store(memory, state.gpr[5], 0, 8);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0xff42dcc3",
        [&kernel](PpuState& state, GuestMemory&) {
            // cellFsClosedir(fd): identified by
            // recomputing the documented NID hash. An
            // unknown handle is CELL_EBADF.
            if (!kernel.erase_guest_directory_handle(
                    static_cast<std::uint32_t>(state.gpr[3])))
                return kCellEbadf;
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNp2:0xaadb7c12",
        [&kernel](PpuState&, GuestMemory&) {
            // sceNp2Term(void): identified by recomputing
            // the documented NID hash; teardown counterpart
            // of sceNp2Init, recorded only.
            kernel.set_np_initialized(false);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sysPrxForUser:0xe6f2c1e7",
        [&kernel](PpuState& state, GuestMemory&) {
            // sys_process_exit(exitcode): identified by
            // recomputing the documented NID hash; void
            // and does not return, so lr is cleared and
            // the code recorded, as sys_ppu_thread_exit
            // does for a thread.
            kernel.set_process_exit_code(state.gpr[3]);
            state.lr = 0;
            return static_cast<std::int64_t>(state.gpr[3]);
        });
    kernel.register_guest_service(
        "sys_net:0xfdb8f926",
        [](PpuState&, GuestMemory&) {
            // sys_net_free_thread_context(void): identified in
            // the public NID table and verified by recomputing
            // the documented hash. This runtime keeps no
            // per-thread network context, so freeing it is a
            // recorded no-op returning ok.
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellSysutil:0x3e22cb4b",
        [](PpuState&, GuestMemory&) {
            // cellMsgDialogOpenErrorCode(error_code, callback,
            // userdata): identified as above. No system dialog
            // exists in this runtime; the request is accepted
            // and no dialog is claimed to be shown.
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_fs:0xaa3b4bcd",
        [](PpuState& state, GuestMemory& memory) {
            // cellFsGetFreeSize(path, block_size*, block_count*):
            // documented signature; block size u32, free block
            // count u64. Reports this runtime's own guest data
            // volume honestly: 4KiB blocks, 1GiB free.
            const std::uint64_t path = state.gpr[3];
            const std::uint64_t block_size = state.gpr[4];
            const std::uint64_t block_count = state.gpr[5];
            if (path == 0 || path >= memory.capacity() ||
                block_size == 0 ||
                block_size > memory.capacity() ||
                4 > memory.capacity() - block_size ||
                block_count == 0 ||
                block_count > memory.capacity() ||
                8 > memory.capacity() - block_count)
                return kCellEinval;
            guest_store(memory, block_size, 4096, 4);
            guest_store(memory, block_count, 262144, 8);
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_crashdump:0xb20f87b3",
        [](PpuState&, GuestMemory&) {
            // sys_crash_dump_set_user_log_area(address, size):
            // identified as above. Registration only; no crash
            // dump is produced by this runtime.
            return kCellOk;
        });
    kernel.register_guest_service(
        "sceNpTrophy:0x370136fe",
        [](PpuState& state, GuestMemory& memory) {
            // sceNpTrophyGetRequiredDiskSpace(context, handle,
            // required_space*): documented signature, u64 out.
            // No trophy set is installed in this runtime, so
            // the required space is zero.
            const std::uint64_t out = state.gpr[5];
            if (out == 0 || out > memory.capacity() ||
                8 > memory.capacity() - out)
                return kCellEinval;
            guest_store(memory, out, 0, 8);
            return kCellOk;
        });
    kernel.register_guest_service(
        "cellGcmSys:0x21397818",
        [](PpuState&, GuestMemory&) {
            // _cellGcmSetFlipCommand(context, buffer_id):
            // identified in the public NID table and verified
            // by recomputing the documented hash. Flip request
            // registration only; no scanout is claimed.
            return kCellOk;
        });
    kernel.register_guest_service(
        "sys_io:0x5baf30fb",
        [](PpuState&, GuestMemory&) {
            // cellMouseGetInfo(info): identified by recomputing
            // the documented NID hash. No mouse library is
            // initialised in this runtime, so the documented
            // CELL_MOUSE_ERROR_UNINITIALIZED is returned and
            // the record is left untouched.
            return static_cast<int>(0x80121204u);
        });
    kernel.register_guest_service(
        "sysPrxForUser:0x8461e528",
        [&kernel](PpuState&, GuestMemory&) {
            return sys_time_get_system_time(kernel);
        });
}

void handle_syscall(Kernel& kernel, PpuState& state, GuestMemory& memory) {
    const std::uint64_t number = state.gpr[11];
    if (number >= 91 && number <= 94) {
        // Semaphore family (LV2 table): 91 destroy, 92 wait,
        // 93 trywait, 94 post. Waiting is cooperative: pending
        // guest threads run first, then the counter is retried.
        Kernel::Semaphore* sem = kernel.find_semaphore(
            static_cast<std::uint32_t>(state.gpr[3]));
        if (sem == nullptr) {
            // Unknown id is a plain error. No yield-retry: a
            // zeroed id field would otherwise retry forever
            // and the guest never sees the failure.
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        if (number == 91) {
            kernel.erase_semaphore(
                static_cast<std::uint32_t>(state.gpr[3]));
            state.gpr[3] = kCellOk;
            return;
        }
        if (number == 94) {
            const std::int64_t amount =
                state.gpr[4] == 0
                    ? 1
                    : static_cast<std::int64_t>(state.gpr[4]);
            sem->value += amount;
            if (sem->maximum > 0 && sem->value > sem->maximum)
                sem->value = sem->maximum;
            state.gpr[3] = kCellOk;
            return;
        }
        if (sem->value <= 0 && number == 92 &&
            state.gpr[4] == 0 && state.thread_id == 1) {
            // Main thread blocking wait (timeout 0): run
            // pending guest threads in progress rounds, as
            // join and usleep do, until a post lands or a
            // round makes no progress (deadlock or idle pool).
            for (int round = 0; round < 256; ++round) {
                sem = kernel.find_semaphore(
                    static_cast<std::uint32_t>(state.gpr[3]));
                if (sem == nullptr || sem->value > 0)
                    break;
                if (!kernel.run_pending_guest_threads(
                        memory, 4000000))
                    break;
            }
            sem = kernel.find_semaphore(
                static_cast<std::uint32_t>(state.gpr[3]));
        }
        if (sem != nullptr && sem->value > 0) {
            --sem->value;
            state.gpr[3] = kCellOk;
        } else if (number == 92 && state.gpr[4] == 0 &&
                   state.thread_id != 1) {
            // Guest thread blocking wait: yield for retry on
            // resume, result untouched. Returning a timeout
            // error here makes a worker pool tear itself down
            // while its creator is still working, and running
            // pending threads nested inside the wait reorders
            // the pool against its creator.
            state.yielded = true;
        } else {
            if (number == 92)
                state.yielded = true;
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(
                    static_cast<int>(0x8001000au)));
        }
        return;
    }
    if (number == 872) {
        // sys_get_openpsid(ptr): documented LV2 syscall; a
        // 16-byte console id. This runtime has no console id
        // and reports zero.
        if (state.gpr[3] > memory.capacity() ||
            16 > memory.capacity() - state.gpr[3]) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        guest_store(memory, state.gpr[3], 0, 8);
        guest_store(memory, state.gpr[3] + 8, 0, 8);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 47) {
        // sys_ppu_thread_set_priority(thread_id, priority):
        // documented on the PS3 Developer wiki LV2 syscall table.
        // Priorities run 0..3071; the value is recorded on the
        // guest thread. Cooperative scheduling order is unchanged.
        Kernel::GuestThread* thread = kernel.find_guest_thread(
            static_cast<std::uint32_t>(state.gpr[3]));
        if (thread == nullptr || state.gpr[4] > 3071) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        thread->priority = static_cast<std::uint32_t>(state.gpr[4]);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 44) {
        // sys_ppu_thread_join(thread_id, vptr): documented on
        // the PS3 Developer wiki LV2 syscall table. Join blocks
        // until the thread exits, so pending guest threads run
        // cooperatively in rounds until it finishes (bounded,
        // so a deadlocked guest cannot hang the host forever);
        // the exit code is written as u64 through vptr.
        for (int round = 0; round < 256; ++round) {
            Kernel::GuestThread* pending =
                kernel.find_guest_thread(
                    static_cast<std::uint32_t>(state.gpr[3]));
            if (pending == nullptr || pending->finished)
                break;
            kernel.run_pending_guest_threads(memory, 4000000);
        }
        Kernel::GuestThread* thread = kernel.find_guest_thread(
            static_cast<std::uint32_t>(state.gpr[3]));
        if (thread == nullptr || !thread->finished ||
            (state.gpr[4] != 0 &&
             (state.gpr[4] > memory.capacity() ||
              8 > memory.capacity() - state.gpr[4]))) {
            state.gpr[3] = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(kCellEinval));
            return;
        }
        if (state.gpr[4] != 0)
            guest_store(memory, state.gpr[4], thread->exit_code, 8);
        state.gpr[3] = kCellOk;
        return;
    }
    if (number == 141) {
        // sys_timer_usleep(usecond_t): documented on the PS3
        // Developer wiki LV2 syscall table. The calling thread
        // sleeps for the requested microseconds; this runtime
        // sleeps the host thread, rounded up to milliseconds.
        const std::uint64_t us = state.gpr[3];
        // Cooperative scheduling point: pending guest threads
        // run in rounds while they make progress, as they
        // would concurrently during the sleep on hardware,
        // bounded so a spinning guest cannot hang the host.
        for (int round = 0; round < 256; ++round) {
            if (!kernel.run_pending_guest_threads(memory,
                                                  4000000))
                break;
        }
        if (us > 0)
            kernel.sleep_ms(
                static_cast<std::uint32_t>((us + 999) / 1000));
        state.gpr[3] = kCellOk;
        return;
    }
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
