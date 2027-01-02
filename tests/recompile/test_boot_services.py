"""Boot services in real request order: synthetic tests.

Covers sys_initialize_tls, sys_lwmutex_create, sys_lwmutex_lock, sys_lwmutex_unlock
and sys_time_get_system_time (sysPrxForUser, identified by the
documented NID hash), syscall 988 through the lifted sc
instruction, syscall 324 sys_memory_container_create and syscall 348
sys_memory_allocate (PSL1GHT sys/memory.h prototypes), and
named refusal of unknown
syscalls.
No game files: all guest memory here is synthetic.
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

import ppu_decode  # noqa: E402
import ppu_lift  # noqa: E402
import service_stubs  # noqa: E402

MAIN = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>

#include "counters/counters.hpp"
#include "guest/guest_memory.hpp"
#include "guest/ppu_state.hpp"
#include "kernel/kernel.hpp"
#include "kernel/log.hpp"
#include "platform/linux/linux_platform.hpp"
#include "services/boot_services.hpp"
#include "services/service_stubs.hpp"

static int failures = 0;
static void check(bool ok, const char* name) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", name); }
}

int main() {
    using namespace lbp3;
    LinuxPlatform platform(".");
    Log log;
    Counters counters;
    Kernel kernel(platform, log, counters);
    guest::services::register_boot_services(kernel);
    GuestMemory memory(4u << 20);
    // Reserve the low arena the way a loader reserves the image.
    memory.allocate(0x10000);

    // TLS template at 0x20000: 8 file bytes, 16 virtual bytes.
    const std::uint8_t tmpl[8] = {1,2,3,4,5,6,7,8};
    std::memcpy(memory.data(0x20000), tmpl, 8);
    kernel.set_tls_template(0x20000, 8, 16);

    PpuState s;
    const auto* tls = guest::services::find_service_stub(0x10100);
    check(tls != nullptr, "tls stub bound");
    s.lr = 0x5000;
    if (tls) tls->call(kernel, s, memory);
    check(static_cast<std::int64_t>(s.gpr[3]) == 0, "tls returns ok");
    check(s.pc == 0x5000, "tls resumes at lr");
    check(s.gpr[13] != 0, "tls sets thread pointer");
    const std::uint64_t block = s.gpr[13] - 0x7000;
    check(std::memcmp(memory.data(static_cast<std::size_t>(block)),
                      tmpl, 8) == 0, "tls template copied");
    bool tail_zero = true;
    for (int i = 8; i < 16; ++i)
        tail_zero = tail_zero && memory.data(
            static_cast<std::size_t>(block))[i] == 0;
    check(tail_zero, "tls tail zeroed");

    // lwmutex_create: attr protocol=2 recursive=0x10 name "_lc_mtx".
    const std::uint64_t attr = 0x21000;
    guest_store(memory, attr, 2, 4);
    guest_store(memory, attr + 4, 0x10, 4);
    std::memcpy(memory.data(static_cast<std::size_t>(attr + 8)),
                "_lc_mtx", 8);
    PpuState m;
    m.gpr[3] = 0x22000;
    m.gpr[4] = attr;
    m.lr = 0x6000;
    const auto* mutex = guest::services::find_service_stub(0x10120);
    check(mutex != nullptr, "lwmutex stub bound");
    if (mutex) mutex->call(kernel, m, memory);
    check(static_cast<std::int64_t>(m.gpr[3]) == 0, "lwmutex ok");
    check(m.pc == 0x6000, "lwmutex resumes at lr");
    check(guest_load(memory, 0x22000, 8).value_or(1) == 0,
          "lwmutex lock word clear");
    check(kernel.lwmutex_count() == 1, "lwmutex registered");

    // Invalid protocol is refused with CELL_EINVAL, nothing written.
    guest_store(memory, attr, 99, 4);
    PpuState bad;
    bad.gpr[3] = 0x23000;
    bad.gpr[4] = attr;
    if (mutex) mutex->call(kernel, bad, memory);
    check(static_cast<std::uint32_t>(bad.gpr[3]) == 0x80010002u,
          "lwmutex bad protocol einval");
    check(kernel.lwmutex_count() == 1, "lwmutex bad not registered");

    // lwmutex_lock on the created non-recursive mutex: first
    // lock acquires (lock word and recursive count set), a
    // second lock by the only thread is CELL_EDEADLK.
    const auto* lock_stub = guest::services::find_service_stub(0x10160);
    check(lock_stub != nullptr, "lwmutex lock stub bound");
    PpuState lock1;
    lock1.gpr[3] = 0x22000;
    lock1.gpr[4] = 0;   // SYS_NO_TIMEOUT
    lock1.lr = 0x6100;
    if (lock_stub) lock_stub->call(kernel, lock1, memory);
    check(static_cast<std::int64_t>(lock1.gpr[3]) == 0,
          "lwmutex lock ok");
    check(lock1.pc == 0x6100, "lwmutex lock resumes at lr");
    check(guest_load(memory, 0x22000, 4).value_or(0) == 1,
          "lwmutex lock word set");
    check(guest_load(memory, 0x2200c, 4).value_or(0) == 1,
          "lwmutex recursive count one");
    PpuState lock2;
    lock2.gpr[3] = 0x22000;
    lock2.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock2, memory);
    check(static_cast<std::uint32_t>(lock2.gpr[3]) == 0x80010008u,
          "lwmutex relock non-recursive edeadlk");

    // A recursive mutex counts repeated locks by its holder,
    // and a statically initialised control block (valid
    // attribute word, never created through the service) locks
    // and registers on first use. A bad control address is
    // CELL_EINVAL.
    guest_store(memory, 0x23508, 2 | 0x20, 4);
    PpuState lock3;
    lock3.gpr[3] = 0x23500;
    lock3.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock3, memory);
    check(static_cast<std::int64_t>(lock3.gpr[3]) == 0,
          "lwmutex static lock ok");
    PpuState lock4;
    lock4.gpr[3] = 0x23500;
    lock4.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock4, memory);
    check(static_cast<std::int64_t>(lock4.gpr[3]) == 0,
          "lwmutex recursive relock ok");
    check(guest_load(memory, 0x2350c, 4).value_or(0) == 2,
          "lwmutex recursive count two");
    check(kernel.lwmutex_count() == 2,
          "lwmutex static registered on lock");

    // An all-zero control block (the guest CRT's zero static
    // initializer) locks as an unlocked recursive mutex and
    // is initialised in place; relocking it counts again.
    PpuState lock5;
    lock5.gpr[3] = 0x23800;
    lock5.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock5, memory);
    check(static_cast<std::int64_t>(lock5.gpr[3]) == 0,
          "lwmutex zero control lock ok");
    check(guest_load(memory, 0x23808, 4).value_or(0) == (2 | 0x20),
          "lwmutex zero control initialised");
    PpuState lock6;
    lock6.gpr[3] = 0x23800;
    lock6.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock6, memory);
    check(static_cast<std::int64_t>(lock6.gpr[3]) == 0,
          "lwmutex zero control relock recursive ok");
    check(guest_load(memory, 0x2380c, 4).value_or(0) == 2,
          "lwmutex zero control recursive count two");
    check(kernel.lwmutex_count() == 3,
          "lwmutex zero control registered");
    PpuState lock_bad;
    lock_bad.gpr[3] = 0x7fffffff;
    if (lock_stub) lock_stub->call(kernel, lock_bad, memory);
    check(static_cast<std::uint32_t>(lock_bad.gpr[3]) ==
              0x80010002u,
          "lwmutex lock bad control einval");

    // lwmutex_unlock: releasing the zero-initialised mutex
    // clears its lock word; unlocking it again, or a mutex
    // never held, is CELL_EPERM. The recursive mutex needs
    // both holds released. A lock word the guest set itself
    // on an unseen control block unlocks and registers.
    const auto* unlock_stub =
        guest::services::find_service_stub(0x10180);
    check(unlock_stub != nullptr, "lwmutex unlock stub bound");
    PpuState unlock1;
    unlock1.gpr[3] = 0x23800;
    unlock1.lr = 0x6200;
    if (unlock_stub) unlock_stub->call(kernel, unlock1, memory);
    check(static_cast<std::int64_t>(unlock1.gpr[3]) == 0,
          "lwmutex unlock ok");
    check(unlock1.pc == 0x6200, "lwmutex unlock resumes at lr");
    check(guest_load(memory, 0x23800, 4).value_or(0) == 1,
          "lwmutex unlock one recursive hold remains");
    PpuState unlock2;
    unlock2.gpr[3] = 0x23800;
    if (unlock_stub) unlock_stub->call(kernel, unlock2, memory);
    check(static_cast<std::int64_t>(unlock2.gpr[3]) == 0,
          "lwmutex unlock second recursive hold ok");
    check(guest_load(memory, 0x23800, 4).value_or(1) == 0,
          "lwmutex unlock clears lock word");
    PpuState unlock2b;
    unlock2b.gpr[3] = 0x23800;
    if (unlock_stub) unlock_stub->call(kernel, unlock2b, memory);
    check(static_cast<std::uint32_t>(unlock2b.gpr[3]) ==
              0x80010009u,
          "lwmutex unlock not held eperm");
    for (int i = 0; i < 2; ++i) {
        PpuState unlock_rec;
        unlock_rec.gpr[3] = 0x23500;
        if (unlock_stub)
            unlock_stub->call(kernel, unlock_rec, memory);
        check(static_cast<std::int64_t>(unlock_rec.gpr[3]) == 0,
              "lwmutex recursive unlock ok");
    }
    check(guest_load(memory, 0x23500, 4).value_or(1) == 0,
          "lwmutex recursive fully released");
    guest_store(memory, 0x23b00, 1, 4);
    PpuState unlock_guest;
    unlock_guest.gpr[3] = 0x23b00;
    if (unlock_stub) unlock_stub->call(kernel, unlock_guest, memory);
    check(static_cast<std::int64_t>(unlock_guest.gpr[3]) == 0,
          "lwmutex guest-set lock word unlock ok");
    check(guest_load(memory, 0x23b00, 4).value_or(1) == 0,
          "lwmutex guest-set lock word cleared");
    // A static-initialiser control block (attribute words
    // 0x10, clear lock word) unlocks, and the pattern
    // reappearing is a fresh inline hold that unlocks again.
    guest_store(memory, 0x23c04, 0x10, 4);
    guest_store(memory, 0x23c08, 0x10, 4);
    PpuState unlock_static;
    unlock_static.gpr[3] = 0x23c00;
    if (unlock_stub)
        unlock_stub->call(kernel, unlock_static, memory);
    check(static_cast<std::int64_t>(unlock_static.gpr[3]) == 0,
          "lwmutex static unlock ok");
    PpuState unlock_static2;
    unlock_static2.gpr[3] = 0x23c00;
    if (unlock_stub)
        unlock_stub->call(kernel, unlock_static2, memory);
    check(static_cast<std::int64_t>(unlock_static2.gpr[3]) == 0,
          "lwmutex static second unlock ok");
    // Inline release through the lock word reconciles: the
    // created mutex is still held in the registry, the guest
    // clears its lock word directly, and locking it again
    // acquires instead of deadlocking. Inline acquire likewise
    // unlocks through the service.
    guest_store(memory, 0x22000, 0, 4);
    PpuState lock_inline;
    lock_inline.gpr[3] = 0x22000;
    lock_inline.gpr[4] = 0;
    if (lock_stub) lock_stub->call(kernel, lock_inline, memory);
    check(static_cast<std::int64_t>(lock_inline.gpr[3]) == 0,
          "lwmutex lock after inline release ok");
    PpuState unlock_inline;
    unlock_inline.gpr[3] = 0x22000;
    if (unlock_stub)
        unlock_stub->call(kernel, unlock_inline, memory);
    check(static_cast<std::int64_t>(unlock_inline.gpr[3]) == 0,
          "lwmutex unlock after inline release ok");
    guest_store(memory, 0x22000, 1, 4);
    PpuState unlock_inline2;
    unlock_inline2.gpr[3] = 0x22000;
    if (unlock_stub)
        unlock_stub->call(kernel, unlock_inline2, memory);
    check(static_cast<std::int64_t>(unlock_inline2.gpr[3]) == 0,
          "lwmutex unlock after inline acquire ok");
    PpuState unlock_bad;
    unlock_bad.gpr[3] = 0x7fffffff;
    if (unlock_stub) unlock_stub->call(kernel, unlock_bad, memory);
    check(static_cast<std::uint32_t>(unlock_bad.gpr[3]) ==
              0x80010002u,
          "lwmutex unlock bad control einval");

    // sys_time_get_system_time: monotonic microseconds in r3,
    // 64-bit. Leftover argument registers (as observed in the
    // real call) must not change the result.
    const auto* time_stub = guest::services::find_service_stub(0x10140);
    check(time_stub != nullptr, "system time stub bound");
    PpuState t1;
    t1.gpr[3] = 0x10000;
    t1.gpr[5] = static_cast<std::uint64_t>(-1);
    t1.lr = 0x7000;
    if (time_stub) time_stub->call(kernel, t1, memory);
    check(t1.pc == 0x7000, "system time resumes at lr");
    const std::int64_t first = static_cast<std::int64_t>(t1.gpr[3]);
    check(first > 0, "system time positive");
    check(first < 9000000000000000LL, "system time plausible magnitude");
    kernel.sleep_ms(5);
    PpuState t2;
    t2.lr = 0x7000;
    if (time_stub) time_stub->call(kernel, t2, memory);
    const std::int64_t second = static_cast<std::int64_t>(t2.gpr[3]);
    check(second >= first, "system time monotonic non-decreasing");
    // A 5 ms sleep advances a microsecond clock by thousands,
    // not by ~5 (milliseconds) or ~5,000,000 (nanoseconds).
    check(second - first >= 1000 && second - first <= 500000,
          "system time unit is microseconds");

    // sys_ppu_thread_get_id(thread_id*): writes the calling
    // thread's id as u32 and returns ok; bad pointer is einval.
    const auto* tid_stub = guest::services::find_service_stub(0x101A0);
    check(tid_stub != nullptr, "thread id stub bound");
    PpuState tid;
    tid.gpr[3] = 0x26000;
    tid.lr = 0x7000;
    if (tid_stub) tid_stub->call(kernel, tid, memory);
    check(static_cast<std::int64_t>(tid.gpr[3]) == 0,
          "thread id returns ok");
    check(guest_load(memory, 0x26000, 4).value_or(0) != 0,
          "thread id written nonzero");
    PpuState tid_bad;
    tid_bad.gpr[3] = 0x7fffffff;
    if (tid_stub) tid_stub->call(kernel, tid_bad, memory);
    check(static_cast<std::uint32_t>(tid_bad.gpr[3]) == 0x80010002u,
          "thread id bad pointer einval");

    // Syscall 988 through the handler the dispatcher installs.
    PpuState c;
    c.gpr[11] = 988;
    c.gpr[3] = 4;
    c.gpr[4] = 0;
    guest::services::handle_syscall(kernel, c, memory);
    check(static_cast<std::int64_t>(c.gpr[3]) == 0, "syscall 988 ok");
    check(!c.trapped, "syscall 988 no trap");
    check(kernel.exception_handler_mask() == 4, "syscall 988 recorded");

    PpuState bad_sc;
    bad_sc.gpr[11] = 988;
    bad_sc.gpr[3] = 3;
    guest::services::handle_syscall(kernel, bad_sc, memory);
    check(static_cast<std::uint32_t>(bad_sc.gpr[3]) == 0x80010002u,
          "syscall 988 bad mask einval");

    // Syscall 147: sys_time_get_timebase_frequency(void) returns
    // the PS3 timebase rate, 79.8 MHz, in r3.
    PpuState tb_freq;
    tb_freq.gpr[11] = 147;
    guest::services::handle_syscall(kernel, tb_freq, memory);
    check(tb_freq.gpr[3] == 79800000ULL, "syscall 147 timebase freq");
    check(!tb_freq.trapped, "syscall 147 no trap");

    // Syscall 145: sys_time_get_current_time(sec*, nsec*) writes
    // both as u64 and returns ok; bad pointer is einval.
    PpuState now;
    now.gpr[11] = 145;
    now.gpr[3] = 0x26100;
    now.gpr[4] = 0x26108;
    guest::services::handle_syscall(kernel, now, memory);
    check(static_cast<std::int64_t>(now.gpr[3]) == 0,
          "syscall 145 ok");
    check(guest_load(memory, 0x26108, 8).value_or(0) < 1000000000ULL,
          "syscall 145 nsec in range");
    PpuState now_bad;
    now_bad.gpr[11] = 145;
    now_bad.gpr[3] = 0x7fffffff;
    now_bad.gpr[4] = 0x26108;
    guest::services::handle_syscall(kernel, now_bad, memory);
    check(static_cast<std::uint32_t>(now_bad.gpr[3]) == 0x80010002u,
          "syscall 145 bad pointer einval");

    // Syscall 144: sys_time_get_timezone(int*, int*) writes both
    // as s32 (this runtime reports UTC, no summertime).
    guest_store(memory, 0x26200, 0x7fffffff, 4);
    guest_store(memory, 0x26204, 0x7fffffff, 4);
    PpuState tz;
    tz.gpr[11] = 144;
    tz.gpr[3] = 0x26200;
    tz.gpr[4] = 0x26204;
    guest::services::handle_syscall(kernel, tz, memory);
    check(static_cast<std::int64_t>(tz.gpr[3]) == 0, "syscall 144 ok");
    check(guest_load(memory, 0x26200, 4).value_or(1) == 0,
          "syscall 144 timezone zero");
    check(guest_load(memory, 0x26204, 4).value_or(1) == 0,
          "syscall 144 summertime zero");

    // Syscall 90: sys_semaphore_create(sem*, attr, initial, max)
    // writes a nonzero semaphore id as u32 and returns ok.
    PpuState sem;
    sem.gpr[11] = 90;
    sem.gpr[3] = 0x26300;
    sem.gpr[4] = 0x26310;
    sem.gpr[5] = 0;
    sem.gpr[6] = 0x7fffffff;
    guest::services::handle_syscall(kernel, sem, memory);
    check(static_cast<std::int64_t>(sem.gpr[3]) == 0, "syscall 90 ok");
    check(guest_load(memory, 0x26300, 4).value_or(0) != 0,
          "syscall 90 id written nonzero");
    check(kernel.semaphore_count() == 1, "syscall 90 registered");

    // Syscall 352: user memory size {u32 total, u32 available}.
    PpuState mem_info;
    mem_info.gpr[11] = 352;
    mem_info.gpr[3] = 0x24000;
    guest::services::handle_syscall(kernel, mem_info, memory);
    check(static_cast<std::int64_t>(mem_info.gpr[3]) == 0,
          "syscall 352 ok");
    check(guest_load(memory, 0x24000, 4).value_or(0) == (4u << 20),
          "syscall 352 total is arena capacity");
    const std::uint64_t avail =
        guest_load(memory, 0x24004, 4).value_or(0);
    check(avail > 0 && avail < (4u << 20), "syscall 352 available");

    // Syscall 403: sys_tty_write(ch, buf, len, pwritelen).
    std::memcpy(memory.data(0x25000), "hello tty\n", 10);
    PpuState tty;
    tty.gpr[11] = 403;
    tty.gpr[3] = 1;
    tty.gpr[4] = 0x25000;
    tty.gpr[5] = 10;
    tty.gpr[6] = 0x25020;
    guest::services::handle_syscall(kernel, tty, memory);
    check(static_cast<std::int64_t>(tty.gpr[3]) == 0, "tty write ok");
    check(guest_load(memory, 0x25020, 4).value_or(0) == 10,
          "tty write length reported");

    // Syscall 324: sys_memory_container_create(container*, size).
    PpuState container;
    container.gpr[11] = 324;
    container.gpr[3] = 0x26000;
    container.gpr[4] = 0x10000;
    guest::services::handle_syscall(kernel, container, memory);
    check(static_cast<std::int64_t>(container.gpr[3]) == 0,
          "container create ok");
    const std::uint64_t container_id =
        guest_load(memory, 0x26000, 4).value_or(0);
    check(container_id != 0, "container id written");
    check(kernel.memory_container_count() == 1,
          "container registered");
    const auto* created = kernel.memory_container(
        static_cast<std::uint32_t>(container_id));
    check(created != nullptr && created->size == 0x10000,
          "container size recorded");
    PpuState container2;
    container2.gpr[11] = 324;
    container2.gpr[3] = 0x26004;
    container2.gpr[4] = 0x10000;
    guest::services::handle_syscall(kernel, container2, memory);
    check(guest_load(memory, 0x26004, 4).value_or(0) !=
              container_id,
          "second container id distinct");
    PpuState container_bad;
    container_bad.gpr[11] = 324;
    container_bad.gpr[3] = 0x26008;
    container_bad.gpr[4] = 0;
    guest::services::handle_syscall(kernel, container_bad, memory);
    check(static_cast<std::uint32_t>(container_bad.gpr[3]) ==
              0x80010002u,
          "container zero size einval");
    PpuState container_huge;
    container_huge.gpr[11] = 324;
    container_huge.gpr[3] = 0x26008;
    container_huge.gpr[4] = 0x40000000;
    guest::services::handle_syscall(kernel, container_huge, memory);
    check(static_cast<std::uint32_t>(container_huge.gpr[3]) ==
              0x80010004u,
          "container oversize enomem");
    check(kernel.memory_container_count() == 2,
          "failed containers not registered");

    // Syscall 350: allocate the whole first container at 1M
    // page alignment (flags 0x400), address written as u32.
    PpuState alloc;
    alloc.gpr[11] = 350;
    alloc.gpr[3] = 0x10000;
    alloc.gpr[4] = container_id;
    alloc.gpr[5] = 0x400;
    alloc.gpr[6] = 0x26010;
    guest::services::handle_syscall(kernel, alloc, memory);
    check(static_cast<std::int64_t>(alloc.gpr[3]) == 0,
          "allocate from container ok");
    const std::uint64_t alloc_addr =
        guest_load(memory, 0x26010, 4).value_or(0);
    check(alloc_addr != 0 && alloc_addr % 0x100000 == 0,
          "allocate from container address aligned");
    check(created != nullptr && alloc_addr >= created->base &&
              alloc_addr + 0x10000 <= created->base + created->size,
          "allocate from container inside container");
    PpuState alloc_more;
    alloc_more.gpr[11] = 350;
    alloc_more.gpr[3] = 0x10000;
    alloc_more.gpr[4] = container_id;
    alloc_more.gpr[5] = 0x200;
    alloc_more.gpr[6] = 0x26014;
    guest::services::handle_syscall(kernel, alloc_more, memory);
    check(static_cast<std::uint32_t>(alloc_more.gpr[3]) ==
              0x80010004u,
          "allocate past container enomem");
    PpuState alloc_bad;
    alloc_bad.gpr[11] = 350;
    alloc_bad.gpr[3] = 0x10000;
    alloc_bad.gpr[4] = 9999;
    alloc_bad.gpr[5] = 0x400;
    alloc_bad.gpr[6] = 0x26014;
    guest::services::handle_syscall(kernel, alloc_bad, memory);
    check(static_cast<std::uint32_t>(alloc_bad.gpr[3]) ==
              0x80010002u,
          "allocate unknown container einval");


    // Syscall 348: sys_memory_allocate(size, flags, alloc_addr*).
    // Flags 0x400 is SYS_MEMORY_PAGE_SIZE_1M: the block is
    // 1 MiB aligned and its address written as a u32. A second
    // allocation does not overlap the first. Zero size, unknown
    // flag bits and an oversize request are named errors.
    PpuState mem_alloc;
    mem_alloc.gpr[11] = 348;
    mem_alloc.gpr[3] = 0x10000;
    mem_alloc.gpr[4] = 0x400;
    mem_alloc.gpr[5] = 0x26018;
    guest::services::handle_syscall(kernel, mem_alloc, memory);
    check(static_cast<std::int64_t>(mem_alloc.gpr[3]) == 0,
          "memory allocate ok");
    const std::uint64_t mem_addr =
        guest_load(memory, 0x26018, 4).value_or(0);
    check(mem_addr != 0 && mem_addr % 0x100000 == 0,
          "memory allocate address 1m aligned");
    PpuState mem_alloc2;
    mem_alloc2.gpr[11] = 348;
    mem_alloc2.gpr[3] = 0x10000;
    mem_alloc2.gpr[4] = 0x200;
    mem_alloc2.gpr[5] = 0x2601c;
    guest::services::handle_syscall(kernel, mem_alloc2, memory);
    const std::uint64_t mem_addr2 =
        guest_load(memory, 0x2601c, 4).value_or(0);
    check(static_cast<std::int64_t>(mem_alloc2.gpr[3]) == 0 &&
              mem_addr2 >= mem_addr + 0x10000,
          "memory allocate second block after first");
    PpuState mem_bad;
    mem_bad.gpr[11] = 348;
    mem_bad.gpr[3] = 0;
    mem_bad.gpr[4] = 0x400;
    mem_bad.gpr[5] = 0x26018;
    guest::services::handle_syscall(kernel, mem_bad, memory);
    check(static_cast<std::uint32_t>(mem_bad.gpr[3]) ==
              0x80010002u,
          "memory allocate zero size einval");
    PpuState mem_flag;
    mem_flag.gpr[11] = 348;
    mem_flag.gpr[3] = 0x10000;
    mem_flag.gpr[4] = 0x10000000;
    mem_flag.gpr[5] = 0x26018;
    guest::services::handle_syscall(kernel, mem_flag, memory);
    check(static_cast<std::uint32_t>(mem_flag.gpr[3]) ==
              0x80010002u,
          "memory allocate unknown flags einval");
    PpuState mem_huge;
    mem_huge.gpr[11] = 348;
    mem_huge.gpr[3] = 0x40000000;
    mem_huge.gpr[4] = 0x400;
    mem_huge.gpr[5] = 0x26018;
    guest::services::handle_syscall(kernel, mem_huge, memory);
    check(static_cast<std::uint32_t>(mem_huge.gpr[3]) ==
              0x80010004u,
          "memory allocate oversize enomem");

    PpuState unknown;
    unknown.gpr[11] = 4242;
    guest::services::handle_syscall(kernel, unknown, memory);
    check(unknown.trapped, "unknown syscall traps");
    check(std::strcmp(unknown.trap_reason, "syscall") == 0,
          "unknown syscall named");

    std::printf(failures ? "FAILURES %d\n" : "ALL OK\n", failures);
    return failures ? 1 : 0;
}
"""


class BootServicesTest(unittest.TestCase):
    def test_boot_services_synthetic(self):
        imports = [{
            "library": "sysPrxForUser",
            "num_func": 6,
            "func_nids": [0x744680A2, 0x2F85C0EF, 0x8461E528,
                          0x1573DC3F, 0x1BC200F4, 0x350D454E],
            "func_entries": [0x10100, 0x10120, 0x10140, 0x10160,
                             0x10180, 0x101A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }]
        result = service_stubs.generate_service_stubs(imports)
        self.assertEqual(result["errors"], [])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            with open(os.path.join(tmp, "stubs.cpp"), "w") as f:
                f.write(result["source"])
            with open(os.path.join(tmp, "main.cpp"), "w") as f:
                f.write(MAIN)
            engine = os.path.join(ROOT, "engine")
            sources = [
                os.path.join(tmp, "main.cpp"),
                os.path.join(tmp, "stubs.cpp"),
                os.path.join(engine, "counters", "counters.cpp"),
                os.path.join(engine, "guest", "guest_memory.cpp"),
                os.path.join(engine, "kernel", "kernel.cpp"),
                os.path.join(engine, "kernel", "log.cpp"),
                os.path.join(engine, "platform", "linux",
                             "linux_platform.cpp"),
                os.path.join(engine, "services", "boot_services.cpp"),
            ]
            exe = os.path.join(tmp, "boot_test")
            build = subprocess.run(
                ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                 "-I", engine, *sources, "-o", exe, "-pthread"],
                capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([exe], capture_output=True, text=True,
                                 cwd=tmp)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("ALL OK", run.stdout)

    def test_sc_lift_calls_syscall_handler(self):
        # sc encoding: opcode 17, LEV 0.
        instr = ppu_decode.decode((17 << 26) | 2, 0x1000)
        self.assertIsNotNone(instr)
        lines = ppu_lift._emit(instr, {})
        joined = "\n".join(lines)
        self.assertIn("syscall_handler", joined)


if __name__ == "__main__":
    unittest.main()
