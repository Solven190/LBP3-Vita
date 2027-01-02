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
    check(guest_load(memory, 0x26000, 8).value_or(0) == 1,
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


    // cellSysutilRegisterCallback(slot, func, userdata) and
    // cellSysutilCheckCallback(): identified by recomputing the
    // documented NID hash. Registration records the callback;
    // check with no pending system event returns ok.
    PpuState reg_cb;
    const auto* reg_stub = guest::services::find_service_stub(0x101C0);
    check(reg_stub != nullptr, "sysutil register stub bound");
    reg_cb.gpr[3] = 0;
    reg_cb.gpr[4] = 0x27000;
    reg_cb.gpr[5] = 0x1234;
    reg_cb.lr = 0x5000;
    if (reg_stub) reg_stub->call(kernel, reg_cb, memory);
    check(static_cast<std::int64_t>(reg_cb.gpr[3]) == 0,
          "sysutil register callback ok");
    check(kernel.sysutil_callback_count() == 1,
          "sysutil callback registered");
    PpuState reg_bad;
    reg_bad.gpr[3] = 99;
    reg_bad.gpr[4] = 0x27000;
    reg_bad.lr = 0x5000;
    if (reg_stub) reg_stub->call(kernel, reg_bad, memory);
    check(static_cast<std::uint32_t>(reg_bad.gpr[3]) ==
              0x80010002u,
          "sysutil register bad slot einval");
    PpuState check_cb;
    const auto* check_stub =
        guest::services::find_service_stub(0x101E0);
    check(check_stub != nullptr, "sysutil check stub bound");
    check_cb.lr = 0x5000;
    if (check_stub) check_stub->call(kernel, check_cb, memory);
    check(static_cast<std::int64_t>(check_cb.gpr[3]) == 0,
          "sysutil check callback ok");

    // Syscall 141: sys_timer_usleep(usecond_t) returns ok and
    // does not trap; a zero sleep is immediate.
    PpuState usleep_state;
    usleep_state.gpr[11] = 141;
    usleep_state.gpr[3] = 1000;
    guest::services::handle_syscall(kernel, usleep_state, memory);
    check(static_cast<std::int64_t>(usleep_state.gpr[3]) == 0,
          "syscall 141 usleep ok");
    check(!usleep_state.trapped, "syscall 141 no trap");


    // sys_ppu_thread_create(thread_id*, entry, arg, prio,
    // stacksize, flags, name): entry is a function descriptor
    // {code, toc, env}. The thread is recorded pending and runs
    // cooperatively through the host runner when the main
    // thread sleeps (syscall 141).
    guest_store(memory, 0x28000, 0x30000, 4);
    guest_store(memory, 0x28004, 0x29000, 4);
    guest_store(memory, 0x28008, 0, 4);
    PpuState create_thread;
    const auto* create_stub =
        guest::services::find_service_stub(0x10200);
    check(create_stub != nullptr, "thread create stub bound");
    create_thread.gpr[3] = 0x28020;
    create_thread.gpr[4] = 0x28000;
    create_thread.gpr[5] = 0x42;
    create_thread.gpr[6] = 1000;
    create_thread.gpr[7] = 0x10000;
    create_thread.gpr[8] = 0;
    create_thread.gpr[9] = 0;
    create_thread.lr = 0x5000;
    if (create_stub) create_stub->call(kernel, create_thread, memory);
    check(static_cast<std::int64_t>(create_thread.gpr[3]) == 0,
          "thread create ok");
    const std::uint64_t new_id =
        guest_load(memory, 0x28020, 8).value_or(0);
    check(new_id != 0 && new_id != 1, "thread create id written");
    check(kernel.guest_thread_count() == 1,
          "thread create pending recorded");
    bool runner_ran = false;
    kernel.set_guest_thread_runner(
        [&](Kernel::GuestThread& thread, GuestMemory&,
            std::uint64_t) {
            runner_ran = true;
            check(thread.state.pc == 0x30000,
                  "thread entry pc from descriptor");
            check(thread.state.gpr[2] == 0x29000,
                  "thread toc from descriptor");
            check(thread.state.gpr[3] == 0x42,
                  "thread arg passed");
            check(thread.state.gpr[1] != 0, "thread stack set");
            check(thread.state.gpr[13] != 0, "thread tls set");
            thread.finished = true;
        });
    PpuState sleep_state;
    sleep_state.gpr[11] = 141;
    sleep_state.gpr[3] = 0;
    guest::services::handle_syscall(kernel, sleep_state, memory);
    check(runner_ran, "usleep runs pending guest thread");


    // sys_ppu_thread_exit(errorcode) in the created thread,
    // then syscall 44 sys_ppu_thread_join(id, vptr) writes the
    // exit code as u64 and returns ok.
    PpuState exit_state;
    const auto* exit_stub =
        guest::services::find_service_stub(0x10220);
    check(exit_stub != nullptr, "thread exit stub bound");
    exit_state.thread_id = static_cast<std::uint32_t>(new_id);
    exit_state.gpr[3] = 0x77;
    exit_state.lr = 0x6000;
    if (exit_stub) exit_stub->call(kernel, exit_state, memory);
    check(exit_state.pc == 0, "thread exit does not return");
    PpuState join_state;
    join_state.gpr[11] = 44;
    join_state.gpr[3] = new_id;
    join_state.gpr[4] = 0x28030;
    guest::services::handle_syscall(kernel, join_state, memory);
    check(static_cast<std::int64_t>(join_state.gpr[3]) == 0,
          "syscall 44 join ok");
    check(guest_load(memory, 0x28030, 8).value_or(0) == 0x77,
          "syscall 44 exit code written");

    // Join blocks until the thread exits: a thread needing
    // several cooperative rounds (finishing only on the third
    // runner invocation) is joined successfully, not failed
    // after one round.
    const std::uint32_t slow_id =
        kernel.create_guest_thread(PpuState{});
    int slow_rounds = 0;
    kernel.set_guest_thread_runner(
        [&](Kernel::GuestThread& thread, GuestMemory&,
            std::uint64_t) {
            if (thread.id == slow_id && ++slow_rounds >= 3) {
                thread.finished = true;
                thread.exit_code = 0x55;
            }
        });
    PpuState slow_join;
    slow_join.gpr[11] = 44;
    slow_join.gpr[3] = slow_id;
    slow_join.gpr[4] = 0x28038;
    guest::services::handle_syscall(kernel, slow_join, memory);
    check(static_cast<std::int64_t>(slow_join.gpr[3]) == 0,
          "syscall 44 join waits rounds");
    check(guest_load(memory, 0x28038, 8).value_or(0) == 0x55,
          "syscall 44 slow exit code written");

    // Usleep runs pending threads in rounds while they make
    // progress: a thread finishing only on the third runner
    // invocation completes during one usleep, instead of the
    // sleeper waking after a single round to find it unfinished.
    const std::uint32_t sleepy_id =
        kernel.create_guest_thread(PpuState{});
    int sleepy_rounds = 0;
    kernel.set_guest_thread_runner(
        [&](Kernel::GuestThread& thread, GuestMemory&,
            std::uint64_t) {
            if (thread.id == sleepy_id && ++sleepy_rounds >= 3)
                thread.finished = true;
        });
    PpuState usleep_rounds;
    usleep_rounds.gpr[11] = 141;
    usleep_rounds.gpr[3] = 0;
    guest::services::handle_syscall(kernel, usleep_rounds,
                                    memory);
    check(kernel.find_guest_thread(sleepy_id)->finished,
          "usleep rounds until pending thread finishes");


    // cellSysmoduleIsLoaded(id) / cellSysmoduleLoadModule(id):
    // identified by recomputing the documented NID hash. A
    // module starts unloaded, load records it, and a second
    // load is ok.
    PpuState is_loaded;
    const auto* is_loaded_stub =
        guest::services::find_service_stub(0x10240);
    check(is_loaded_stub != nullptr, "sysmodule isloaded stub bound");
    is_loaded.gpr[3] = 0;
    is_loaded.lr = 0x5000;
    if (is_loaded_stub) is_loaded_stub->call(kernel, is_loaded, memory);
    check(static_cast<std::uint32_t>(is_loaded.gpr[3]) ==
              0x80012003u,
          "sysmodule not loaded before load");
    PpuState load_module;
    const auto* load_stub =
        guest::services::find_service_stub(0x10260);
    check(load_stub != nullptr, "sysmodule load stub bound");
    load_module.gpr[3] = 0;
    load_module.lr = 0x5000;
    if (load_stub) load_stub->call(kernel, load_module, memory);
    check(static_cast<std::int64_t>(load_module.gpr[3]) == 0,
          "sysmodule load ok");
    PpuState is_loaded2;
    is_loaded2.gpr[3] = 0;
    is_loaded2.lr = 0x5000;
    if (is_loaded_stub) is_loaded_stub->call(kernel, is_loaded2, memory);
    check(static_cast<std::int64_t>(is_loaded2.gpr[3]) == 0,
          "sysmodule loaded after load");

    // sys_lwmutex_destroy(lwmutex): removes the registry entry;
    // destroying an unknown mutex is einval.
    PpuState destroy_mutex;
    const auto* destroy_stub =
        guest::services::find_service_stub(0x10280);
    check(destroy_stub != nullptr, "lwmutex destroy stub bound");
    destroy_mutex.gpr[3] = 0x22000;
    destroy_mutex.lr = 0x5000;
    const std::size_t mutexes_before = kernel.lwmutex_count();
    if (destroy_stub) destroy_stub->call(kernel, destroy_mutex, memory);
    check(static_cast<std::int64_t>(destroy_mutex.gpr[3]) == 0,
          "lwmutex destroy ok");
    check(kernel.lwmutex_count() == mutexes_before - 1,
          "lwmutex destroy unregisters");
    PpuState destroy_again;
    destroy_again.gpr[3] = 0x22000;
    destroy_again.lr = 0x5000;
    if (destroy_stub) destroy_stub->call(kernel, destroy_again, memory);
    check(static_cast<std::uint32_t>(destroy_again.gpr[3]) ==
              0x80010002u,
          "lwmutex destroy unknown einval");


    // sys_net_initialize_network_ex(param): identified by
    // recomputing the documented NID hash. Records the network
    // stack as initialised and returns ok.
    PpuState net_init;
    const auto* net_stub = guest::services::find_service_stub(0x102A0);
    check(net_stub != nullptr, "sys_net init stub bound");
    net_init.gpr[3] = 0x28100;
    net_init.lr = 0x5000;
    if (net_stub) net_stub->call(kernel, net_init, memory);
    check(static_cast<std::int64_t>(net_init.gpr[3]) == 0,
          "sys_net initialize ok");
    check(kernel.network_initialized(), "sys_net recorded");


    // cellNetCtlInit(): identified by recomputing the
    // documented NID hash; returns ok.
    PpuState netctl_init;
    const auto* netctl_stub =
        guest::services::find_service_stub(0x102C0);
    check(netctl_stub != nullptr, "cellNetCtl init stub bound");
    netctl_init.lr = 0x5000;
    if (netctl_stub) netctl_stub->call(kernel, netctl_init, memory);
    check(static_cast<std::int64_t>(netctl_init.gpr[3]) == 0,
          "cellNetCtlInit ok");


    // cellNetCtlGetState(state*): identified by recomputing
    // the documented NID hash. Writes the IP-obtained state
    // (3) and returns ok.
    PpuState net_state;
    const auto* net_state_stub =
        guest::services::find_service_stub(0x102E0);
    check(net_state_stub != nullptr, "cellNetCtl state stub bound");
    guest_store(memory, 0x28110, 0xdead, 4);
    net_state.gpr[3] = 0x28110;
    net_state.lr = 0x5000;
    if (net_state_stub) net_state_stub->call(kernel, net_state, memory);
    check(static_cast<std::int64_t>(net_state.gpr[3]) == 0,
          "cellNetCtlGetState ok");
    check(guest_load(memory, 0x28110, 4).value_or(9) == 3,
          "cellNetCtlGetState ip obtained");


    // cellSysmoduleInitialize(): identified by recomputing
    // the documented NID hash; returns ok.
    PpuState sysmodule_init;
    const auto* sysmodule_init_stub =
        guest::services::find_service_stub(0x10300);
    check(sysmodule_init_stub != nullptr,
          "sysmodule initialize stub bound");
    sysmodule_init.lr = 0x5000;
    if (sysmodule_init_stub)
        sysmodule_init_stub->call(kernel, sysmodule_init, memory);
    check(static_cast<std::int64_t>(sysmodule_init.gpr[3]) == 0,
          "cellSysmoduleInitialize ok");


    // Semaphore syscalls: 94 post, 92 wait, 93 trywait,
    // 91 destroy (LV2 table). Create initial 0 max 2.
    PpuState sem_create;
    sem_create.gpr[11] = 90;
    sem_create.gpr[3] = 0x28120;
    sem_create.gpr[4] = 0x28130;
    sem_create.gpr[5] = 0;
    sem_create.gpr[6] = 2;
    guest_store(memory, 0x28130, 1, 4);
    guest::services::handle_syscall(kernel, sem_create, memory);
    const std::uint64_t sem_id =
        guest_load(memory, 0x28120, 4).value_or(0);
    check(sem_id != 0, "semaphore created");
    PpuState sem_try;
    sem_try.gpr[11] = 93;
    sem_try.gpr[3] = sem_id;
    guest::services::handle_syscall(kernel, sem_try, memory);
    check(sem_try.yielded == false, "trywait does not yield");
    check(static_cast<std::int64_t>(sem_try.gpr[3]) != 0,
          "semaphore trywait empty fails");
    PpuState sem_wait_empty;
    sem_wait_empty.gpr[11] = 92;
    sem_wait_empty.gpr[3] = sem_id;
    guest::services::handle_syscall(kernel, sem_wait_empty, memory);
    check(sem_wait_empty.yielded, "semaphore wait empty yields");
    // A guest thread waiting with timeout 0 blocks: it yields
    // for retry on resume and must not see a timeout error,
    // or a worker pool tears itself down while its creator
    // is still indexing.
    PpuState sem_wait_guest;
    sem_wait_guest.thread_id = 2;
    sem_wait_guest.gpr[11] = 92;
    sem_wait_guest.gpr[3] = sem_id;
    sem_wait_guest.gpr[4] = 0;
    guest::services::handle_syscall(kernel, sem_wait_guest,
                                    memory);
    check(sem_wait_guest.yielded,
          "semaphore guest wait empty yields");
    check(sem_wait_guest.gpr[3] == sem_id,
          "semaphore guest wait empty keeps result for retry");
    // Wait on an id no create has issued: a plain error, no
    // yield-retry, or a zeroed id field would retry forever.
    PpuState sem_wait_unknown;
    sem_wait_unknown.thread_id = 2;
    sem_wait_unknown.gpr[11] = 92;
    sem_wait_unknown.gpr[3] = 0;
    sem_wait_unknown.gpr[4] = 0;
    guest::services::handle_syscall(kernel, sem_wait_unknown,
                                    memory);
    check(!sem_wait_unknown.yielded,
          "semaphore wait unknown id does not yield");
    check(static_cast<std::int64_t>(sem_wait_unknown.gpr[3]) != 0,
          "semaphore wait unknown id fails");
    PpuState sem_post;
    sem_post.gpr[11] = 94;
    sem_post.gpr[3] = sem_id;
    sem_post.gpr[4] = 1;
    guest::services::handle_syscall(kernel, sem_post, memory);
    check(static_cast<std::int64_t>(sem_post.gpr[3]) == 0,
          "semaphore post ok");
    PpuState sem_wait;
    sem_wait.gpr[11] = 92;
    sem_wait.gpr[3] = sem_id;
    sem_wait.gpr[4] = 0;
    guest::services::handle_syscall(kernel, sem_wait, memory);
    check(static_cast<std::int64_t>(sem_wait.gpr[3]) == 0,
          "semaphore wait ok");
    PpuState sem_destroy;
    sem_destroy.gpr[11] = 91;
    sem_destroy.gpr[3] = sem_id;
    guest::services::handle_syscall(kernel, sem_destroy, memory);
    check(static_cast<std::int64_t>(sem_destroy.gpr[3]) == 0,
          "semaphore destroy ok");


    // Syscall 872 sys_get_openpsid(ptr): writes a 16-byte id;
    // this runtime reports a zero id and returns ok.
    PpuState psid;
    psid.gpr[11] = 872;
    psid.gpr[3] = 0x28140;
    guest_store(memory, 0x28140, 0xdead, 8);
    guest::services::handle_syscall(kernel, psid, memory);
    check(static_cast<std::int64_t>(psid.gpr[3]) == 0,
          "syscall 872 ok");
    check(guest_load(memory, 0x28140, 8).value_or(9) == 0,
          "syscall 872 zero id");


    // cellUserInfoGetList(list, number, current): identified
    // by recomputing the documented NID hash. One local user:
    // number 1, current 0.
    PpuState user_list;
    const auto* user_list_stub =
        guest::services::find_service_stub(0x10320);
    check(user_list_stub != nullptr, "cellUserInfo stub bound");
    user_list.gpr[3] = 0x28160;
    user_list.gpr[4] = 0x28170;
    user_list.gpr[5] = 0x28174;
    user_list.lr = 0x5000;
    if (user_list_stub) user_list_stub->call(kernel, user_list, memory);
    check(static_cast<std::int64_t>(user_list.gpr[3]) == 0,
          "cellUserInfoGetList ok");
    check(guest_load(memory, 0x28170, 4).value_or(9) == 1,
          "cellUserInfoGetList one user");


    // sceNpTrophyInit / sceNpTrophyTerm: identified by
    // recomputing the documented NID hash; both return ok.
    for (const std::uint64_t entry : {0x10340ull, 0x10360ull}) {
        PpuState trophy;
        const auto* trophy_stub =
            guest::services::find_service_stub(entry);
        check(trophy_stub != nullptr, "trophy stub bound");
        trophy.lr = 0x5000;
        if (trophy_stub) trophy_stub->call(kernel, trophy, memory);
        check(static_cast<std::int64_t>(trophy.gpr[3]) == 0,
              "trophy init/term ok");
    }


    // sceNpTrophyCreateContext(context, comm_id, comm_sign,
    // options): identified by recomputing the documented NID
    // hash; writes a nonzero context id and returns ok.
    PpuState trophy_ctx;
    const auto* trophy_ctx_stub =
        guest::services::find_service_stub(0x10380);
    check(trophy_ctx_stub != nullptr, "trophy context stub bound");
    trophy_ctx.gpr[3] = 0x28180;
    trophy_ctx.lr = 0x5000;
    if (trophy_ctx_stub) trophy_ctx_stub->call(kernel, trophy_ctx, memory);
    check(static_cast<std::int64_t>(trophy_ctx.gpr[3]) == 0,
          "trophy create context ok");
    check(guest_load(memory, 0x28180, 4).value_or(0) != 0,
          "trophy context id written");


    // sceNpTrophyCreateHandle(handle) writes a nonzero handle;
    // sceNpTrophyDestroyContext(context) returns ok. Both
    // identified by recomputing the documented NID hash.
    PpuState trophy_handle;
    const auto* trophy_handle_stub =
        guest::services::find_service_stub(0x103A0);
    check(trophy_handle_stub != nullptr, "trophy handle stub bound");
    trophy_handle.gpr[3] = 0x28184;
    trophy_handle.lr = 0x5000;
    if (trophy_handle_stub)
        trophy_handle_stub->call(kernel, trophy_handle, memory);
    check(static_cast<std::int64_t>(trophy_handle.gpr[3]) == 0,
          "trophy create handle ok");
    check(guest_load(memory, 0x28184, 4).value_or(0) != 0,
          "trophy handle written");
    PpuState trophy_destroy;
    const auto* trophy_destroy_stub =
        guest::services::find_service_stub(0x103C0);
    check(trophy_destroy_stub != nullptr,
          "trophy destroy stub bound");
    trophy_destroy.gpr[3] = 1;
    trophy_destroy.lr = 0x5000;
    if (trophy_destroy_stub)
        trophy_destroy_stub->call(kernel, trophy_destroy, memory);
    check(static_cast<std::int64_t>(trophy_destroy.gpr[3]) == 0,
          "trophy destroy context ok");


    // cellGameBootCheck(type, attributes, dir_name) and
    // sceNpTrophyDestroyHandle(handle): identified by
    // recomputing the documented NID hash.
    PpuState boot_check;
    const auto* boot_check_stub =
        guest::services::find_service_stub(0x103E0);
    check(boot_check_stub != nullptr, "cellGame stub bound");
    boot_check.gpr[3] = 0x28190;
    boot_check.gpr[4] = 0x28194;
    boot_check.gpr[5] = 0x28198;
    boot_check.lr = 0x5000;
    if (boot_check_stub) boot_check_stub->call(kernel, boot_check, memory);
    check(static_cast<std::int64_t>(boot_check.gpr[3]) == 0,
          "cellGameBootCheck ok");
    PpuState trophy_dhandle;
    const auto* trophy_dhandle_stub =
        guest::services::find_service_stub(0x10400);
    check(trophy_dhandle_stub != nullptr,
          "trophy destroy handle stub bound");
    trophy_dhandle.gpr[3] = 1;
    trophy_dhandle.lr = 0x5000;
    if (trophy_dhandle_stub)
        trophy_dhandle_stub->call(kernel, trophy_dhandle, memory);
    check(static_cast<std::int64_t>(trophy_dhandle.gpr[3]) == 0,
          "trophy destroy handle ok");


    // cellGameGetParamString(id, buffer, size): identified by
    // recomputing the documented NID hash; writes an empty
    // string and returns ok.
    PpuState param_string;
    const auto* param_string_stub =
        guest::services::find_service_stub(0x10420);
    check(param_string_stub != nullptr, "cellGame param stub bound");
    guest_store(memory, 0x281A0, 0xdead, 4);
    param_string.gpr[3] = 100;
    param_string.gpr[4] = 0x281A0;
    param_string.gpr[5] = 10;
    param_string.lr = 0x5000;
    if (param_string_stub)
        param_string_stub->call(kernel, param_string, memory);
    check(static_cast<std::int64_t>(param_string.gpr[3]) == 0,
          "cellGameGetParamString ok");
    check(guest_load(memory, 0x281A0, 1).value_or(9) == 0,
          "cellGameGetParamString empty");


    // cellGameGetParamInt(id, value): identified by
    // recomputing the documented NID hash; writes 0.
    PpuState param_int;
    const auto* param_int_stub =
        guest::services::find_service_stub(0x10440);
    check(param_int_stub != nullptr, "cellGame param int stub bound");
    guest_store(memory, 0x281B0, 0xdead, 4);
    param_int.gpr[3] = 102;
    param_int.gpr[4] = 0x281B0;
    param_int.lr = 0x5000;
    if (param_int_stub) param_int_stub->call(kernel, param_int, memory);
    check(static_cast<std::int64_t>(param_int.gpr[3]) == 0,
          "cellGameGetParamInt ok");
    check(guest_load(memory, 0x281B0, 4).value_or(9) == 0,
          "cellGameGetParamInt zero");


    // cellGameContentPermit(content_info_path, usrdir_path):
    // identified by recomputing the documented NID hash.
    // This runtime boots a disc game (cellGameBootCheck
    // reports disc type 2), so the documented disc paths
    // are written: content info under /dev_bdvd/PS3_GAME
    // and usrdir below it, per the public ps3recomp
    // cellGame implementation (MIT, reference only).
    // Empty paths sent the guest hunting at the root.
    PpuState content_permit;
    const auto* content_permit_stub =
        guest::services::find_service_stub(0x10460);
    check(content_permit_stub != nullptr,
          "cellGame content permit stub bound");
    content_permit.gpr[3] = 0x281C0;
    content_permit.gpr[4] = 0x282C0;
    content_permit.lr = 0x5000;
    if (content_permit_stub)
        content_permit_stub->call(kernel, content_permit, memory);
    check(static_cast<std::int64_t>(content_permit.gpr[3]) == 0,
          "cellGameContentPermit ok");
    check(std::strcmp(reinterpret_cast<const char*>(
                          memory.data(0x281C0)),
                      "/dev_bdvd/PS3_GAME") == 0,
          "cellGameContentPermit content path");
    check(std::strcmp(reinterpret_cast<const char*>(
                          memory.data(0x282C0)),
                      "/dev_bdvd/PS3_GAME/USRDIR") == 0,
          "cellGameContentPermit usrdir path");

    // cellGameDataCheck(type, dir_name, size): identified by
    // recomputing the documented NID hash. The guest treats a
    // negative return as init failure, so existing game data
    // must report ok and zero the size record when given.
    PpuState data_check;
    const auto* data_check_stub =
        guest::services::find_service_stub(0x10480);
    check(data_check_stub != nullptr,
          "cellGame data check stub bound");
    guest_store(memory, 0x283C0, 0x11223344, 4);
    data_check.gpr[3] = 2;
    data_check.gpr[4] = 0x281C0;
    data_check.gpr[5] = 0x283C0;
    data_check.lr = 0x5000;
    if (data_check_stub)
        data_check_stub->call(kernel, data_check, memory);
    check(static_cast<std::int64_t>(data_check.gpr[3]) == 0,
          "cellGameDataCheck ok");
    check(guest_load(memory, 0x283C0, 4).value_or(9) == 0,
          "cellGameDataCheck size zeroed");
    data_check.gpr[3] = 99;
    if (data_check_stub)
        data_check_stub->call(kernel, data_check, memory);
    check(static_cast<std::int64_t>(data_check.gpr[3]) < 0,
          "cellGameDataCheck bad type refused");

    // cellSysCacheMount(param): identified by recomputing the
    // documented NID hash. Param carries cacheId[32] then the
    // getCachePath output field; the guest treats a negative
    // return as init failure.
    PpuState cache_mount;
    const auto* cache_mount_stub =
        guest::services::find_service_stub(0x104A0);
    check(cache_mount_stub != nullptr, "cellSysCache stub bound");
    std::memset(memory.data(0x28400), 0, 1088);
    std::memcpy(memory.data(0x28400), "TESTID", 7);
    cache_mount.gpr[3] = 0x28400;
    cache_mount.lr = 0x5000;
    if (cache_mount_stub)
        cache_mount_stub->call(kernel, cache_mount, memory);
    check(static_cast<std::int64_t>(cache_mount.gpr[3]) == 0,
          "cellSysCacheMount ok");
    check(std::strcmp(reinterpret_cast<const char*>(
              memory.data(0x28400 + 32)),
              "/dev_hdd1/cache/TESTID") == 0,
          "cellSysCacheMount path written");
    cache_mount.gpr[3] = 0;
    if (cache_mount_stub)
        cache_mount_stub->call(kernel, cache_mount, memory);
    check(static_cast<std::int64_t>(cache_mount.gpr[3]) < 0,
          "cellSysCacheMount null refused");

    // cellFsStat(path, stat): identified by recomputing the
    // documented NID hash. The converted data folder exists,
    // so the stat reports a directory.
    PpuState fs_stat;
    const auto* fs_stat_stub =
        guest::services::find_service_stub(0x104C0);
    check(fs_stat_stub != nullptr, "cellFsStat stub bound");
    std::memcpy(memory.data(0x28800), "/dev_hdd1/cache", 16);
    std::memset(memory.data(0x28900), 0xAA, 48);
    fs_stat.gpr[3] = 0x28800;
    fs_stat.gpr[4] = 0x28900;
    fs_stat.lr = 0x5000;
    if (fs_stat_stub)
        fs_stat_stub->call(kernel, fs_stat, memory);
    check(static_cast<std::int64_t>(fs_stat.gpr[3]) == 0,
          "cellFsStat ok");
    check(guest_load(memory, 0x28900, 4).value_or(0) == 0x4000,
          "cellFsStat directory mode");
    fs_stat.gpr[3] = 0;
    if (fs_stat_stub)
        fs_stat_stub->call(kernel, fs_stat, memory);
    check(static_cast<std::int64_t>(fs_stat.gpr[3]) < 0,
          "cellFsStat null refused");

    // cellFsOpen(path, flags, fd, arg, size): identified by
    // recomputing the documented NID hash. An existing file
    // under the guest root opens and yields a descriptor; a
    // missing file is CELL_ENOENT (0x80010006), an escaping
    // path is refused.
    {
        std::FILE* f = std::fopen("guest.txt", "wb");
        check(f != nullptr, "cellFsOpen fixture written");
        if (f) { std::fputs("hi", f); std::fclose(f); }
    }
    PpuState fs_open;
    const auto* fs_open_stub =
        guest::services::find_service_stub(0x104E0);
    check(fs_open_stub != nullptr, "cellFsOpen stub bound");
    std::memcpy(memory.data(0x28A00), "/guest.txt", 11);
    guest_store(memory, 0x28B00, 0xFFFFFFFFu, 4);
    fs_open.gpr[3] = 0x28A00;
    fs_open.gpr[4] = 0;  // read-only
    fs_open.gpr[5] = 0x28B00;
    fs_open.gpr[6] = 0;
    fs_open.gpr[7] = 0;
    fs_open.lr = 0x5000;
    if (fs_open_stub) fs_open_stub->call(kernel, fs_open, memory);
    check(static_cast<std::int64_t>(fs_open.gpr[3]) == 0,
          "cellFsOpen existing ok");
    check(guest_load(memory, 0x28B00, 4).value_or(0xFFFFFFFFu) !=
              0xFFFFFFFFu,
          "cellFsOpen fd written");
    std::memcpy(memory.data(0x28A00), "/missing.bin", 13);
    fs_open.gpr[3] = 0x28A00;
    if (fs_open_stub) fs_open_stub->call(kernel, fs_open, memory);
    check(static_cast<std::uint32_t>(fs_open.gpr[3]) == 0x80010006u,
          "cellFsOpen missing enoent");
    std::memcpy(memory.data(0x28A00), "/../escape", 11);
    fs_open.gpr[3] = 0x28A00;
    if (fs_open_stub) fs_open_stub->call(kernel, fs_open, memory);
    check(static_cast<std::int64_t>(fs_open.gpr[3]) < 0,
          "cellFsOpen escape refused");
    fs_open.gpr[3] = 0;
    if (fs_open_stub) fs_open_stub->call(kernel, fs_open, memory);
    check(static_cast<std::int64_t>(fs_open.gpr[3]) < 0,
          "cellFsOpen null refused");

    // cellFsLseek(fd, offset, whence, pos) and
    // cellFsRead(fd, buf, nbytes, nread): identified by
    // recomputing the documented NID hash. Seek to one byte
    // before end of the two-byte fixture, then read past end:
    // one byte read, position reported.
    {
        std::memcpy(memory.data(0x28A00), "/guest.txt", 11);
        fs_open.gpr[3] = 0x28A00;
        if (fs_open_stub) fs_open_stub->call(kernel, fs_open, memory);
    }
    const std::uint64_t guest_fd =
        guest_load(memory, 0x28B00, 4).value_or(0);
    PpuState fs_seek;
    const auto* fs_seek_stub =
        guest::services::find_service_stub(0x10880);
    check(fs_seek_stub != nullptr, "cellFsLseek stub bound");
    fs_seek.gpr[3] = guest_fd;
    fs_seek.gpr[4] = static_cast<std::uint64_t>(-1);
    fs_seek.gpr[5] = 2;  // SEEK_END
    fs_seek.gpr[6] = 0x28D00;
    fs_seek.lr = 0x5000;
    if (fs_seek_stub) fs_seek_stub->call(kernel, fs_seek, memory);
    check(static_cast<std::int64_t>(fs_seek.gpr[3]) == 0,
          "cellFsLseek ok");
    check(guest_load(memory, 0x28D00, 8).value_or(99) == 1,
          "cellFsLseek position");
    PpuState fs_read;
    const auto* fs_read_stub =
        guest::services::find_service_stub(0x108A0);
    check(fs_read_stub != nullptr, "cellFsRead stub bound");
    fs_read.gpr[3] = guest_fd;
    fs_read.gpr[4] = 0x28E00;
    fs_read.gpr[5] = 8;
    fs_read.gpr[6] = 0x28F00;
    fs_read.lr = 0x5000;
    if (fs_read_stub) fs_read_stub->call(kernel, fs_read, memory);
    check(static_cast<std::int64_t>(fs_read.gpr[3]) == 0,
          "cellFsRead ok");
    check(guest_load(memory, 0x28F00, 8).value_or(99) == 1,
          "cellFsRead nread");
    check(memory.data(0x28E00)[0] == 'i', "cellFsRead byte");
    fs_read.gpr[3] = 9999;
    if (fs_read_stub) fs_read_stub->call(kernel, fs_read, memory);
    check(static_cast<std::int64_t>(fs_read.gpr[3]) < 0,
          "cellFsRead bad fd refused");

    // cellSysutilGetSystemParamInt(id, value): identified by
    // recomputing the documented NID hash. Id 0x111 is the
    // system language; English (US) is value 1. An unknown id
    // or null out-pointer is refused.
    PpuState sys_param;
    const auto* sys_param_stub =
        guest::services::find_service_stub(0x10500);
    check(sys_param_stub != nullptr, "sysutil param stub bound");
    guest_store(memory, 0x28C00, 0xFFFFFFFFu, 4);
    sys_param.gpr[3] = 0x111;
    sys_param.gpr[4] = 0x28C00;
    sys_param.lr = 0x5000;
    if (sys_param_stub)
        sys_param_stub->call(kernel, sys_param, memory);
    check(static_cast<std::int64_t>(sys_param.gpr[3]) == 0,
          "cellSysutilGetSystemParamInt lang ok");
    check(guest_load(memory, 0x28C00, 4).value_or(99) == 1,
          "cellSysutilGetSystemParamInt lang english");
    sys_param.gpr[3] = 0x9999;  // also resets return register
    if (sys_param_stub)
        sys_param_stub->call(kernel, sys_param, memory);
    check(static_cast<std::int64_t>(sys_param.gpr[3]) < 0,
          "cellSysutilGetSystemParamInt bad id refused");
    sys_param.gpr[3] = 0x111;
    sys_param.gpr[4] = 0;
    if (sys_param_stub)
        sys_param_stub->call(kernel, sys_param, memory);
    check(static_cast<std::int64_t>(sys_param.gpr[3]) < 0,
          "cellSysutilGetSystemParamInt null refused");

    // _cellGcmInitBody(context, cmdSize, ioSize, ioAddress):
    // public NID table; signature and context record shape
    // from the public PSL1GHT gcm header. The context record
    // (begin/end/current/callback) is allocated in guest
    // memory and its address written through the out-pointer;
    // the command buffer spans cmdSize bytes at ioAddress.
    PpuState gcm_init;
    const auto* gcm_init_stub =
        guest::services::find_service_stub(0x10520);
    check(gcm_init_stub != nullptr, "gcm init stub bound");
    guest_store(memory, 0x28D00, 0, 4);
    gcm_init.gpr[3] = 0x28D00;
    gcm_init.gpr[4] = 0x10000;   // cmdSize
    gcm_init.gpr[5] = 0x100000;  // ioSize
    gcm_init.gpr[6] = 0x30000;   // ioAddress
    gcm_init.lr = 0x5000;
    if (gcm_init_stub) gcm_init_stub->call(kernel, gcm_init, memory);
    check(static_cast<std::int64_t>(gcm_init.gpr[3]) == 0,
          "_cellGcmInitBody ok");
    const std::uint64_t ctx =
        guest_load(memory, 0x28D00, 4).value_or(0);
    check(ctx != 0, "_cellGcmInitBody context written");
    check(ctx != 0 &&
              guest_load(memory, ctx, 4).value_or(0) == 0x30000 &&
              guest_load(memory, ctx + 4, 4).value_or(0) ==
                  0x30000 + 0x10000 &&
              guest_load(memory, ctx + 8, 4).value_or(0) == 0x30000,
          "_cellGcmInitBody command buffer span");
    gcm_init.gpr[3] = 0;
    if (gcm_init_stub) gcm_init_stub->call(kernel, gcm_init, memory);
    check(static_cast<std::int64_t>(gcm_init.gpr[3]) < 0,
          "_cellGcmInitBody null refused");
    gcm_init.gpr[3] = 0x28D00;
    gcm_init.gpr[4] = 0;
    if (gcm_init_stub) gcm_init_stub->call(kernel, gcm_init, memory);
    check(static_cast<std::int64_t>(gcm_init.gpr[3]) < 0,
          "_cellGcmInitBody zero cmd refused");

    // cellVideoOutGetState(videoOut, deviceIndex, state):
    // identified by recomputing the documented NID hash.
    // The 16-byte state record {state, colorSpace,
    // reserved[6], displayMode{resolutionId, scanMode,
    // conversion, aspect, reserved[2], refreshRates u16}}
    // follows the public ps3recomp cellVideoOut header
    // (MIT, reference only). The primary output reports
    // enabled (0), RGB (1), 720p (2), progressive (1),
    // 16:9 (2), 59.94Hz refresh bit 0x0001; the secondary
    // reports disabled (1). A null state pointer or an
    // unknown output is refused.
    PpuState video_state;
    const auto* video_state_stub =
        guest::services::find_service_stub(0x10540);
    check(video_state_stub != nullptr, "video state stub bound");
    for (int i = 0; i < 16; ++i)
        guest_store(memory, 0x28E00 + i, 0xFF, 1);
    video_state.gpr[3] = 0;  // primary
    video_state.gpr[4] = 0;  // device index
    video_state.gpr[5] = 0x28E00;
    video_state.lr = 0x5000;
    if (video_state_stub)
        video_state_stub->call(kernel, video_state, memory);
    check(static_cast<std::int64_t>(video_state.gpr[3]) == 0,
          "cellVideoOutGetState primary ok");
    check(guest_load(memory, 0x28E00, 1).value_or(99) == 0,
          "cellVideoOutGetState enabled");
    check(guest_load(memory, 0x28E01, 1).value_or(99) == 1,
          "cellVideoOutGetState rgb");
    check(guest_load(memory, 0x28E08, 1).value_or(99) == 2,
          "cellVideoOutGetState 720p");
    check(guest_load(memory, 0x28E09, 1).value_or(99) == 1,
          "cellVideoOutGetState progressive");
    check(guest_load(memory, 0x28E0B, 1).value_or(99) == 2,
          "cellVideoOutGetState 16:9");
    check(guest_load(memory, 0x28E0E, 2).value_or(99) == 0x0001,
          "cellVideoOutGetState refresh 59.94");
    check(guest_load(memory, 0x28E02, 1).value_or(99) == 0 &&
              guest_load(memory, 0x28E0A, 1).value_or(99) == 0,
          "cellVideoOutGetState reserved zeroed");
    video_state.gpr[3] = 1;  // secondary
    if (video_state_stub)
        video_state_stub->call(kernel, video_state, memory);
    check(static_cast<std::int64_t>(video_state.gpr[3]) == 0 &&
              guest_load(memory, 0x28E00, 1).value_or(99) == 1,
          "cellVideoOutGetState secondary disabled");
    video_state.gpr[3] = 0;
    video_state.gpr[5] = 0;
    if (video_state_stub)
        video_state_stub->call(kernel, video_state, memory);
    check(static_cast<std::int64_t>(video_state.gpr[3]) < 0,
          "cellVideoOutGetState null refused");
    video_state.gpr[3] = 7;
    video_state.gpr[5] = 0x28E00;
    if (video_state_stub)
        video_state_stub->call(kernel, video_state, memory);
    check(static_cast<std::int64_t>(video_state.gpr[3]) < 0,
          "cellVideoOutGetState bad output refused");

    // cellVideoOutGetResolution(resolutionId, resolution):
    // identified by recomputing the documented NID hash.
    // The record {width u16, height u16} big-endian and the
    // id table (1=1920x1080, 2=1280x720, 4=720x480,
    // 5=720x576, 10=1600x1080, 11=1440x1080, 12=1280x1080,
    // 13=960x1080) follow the public ps3recomp
    // cellVideoOut header/implementation (MIT, reference
    // only). An unknown id or null pointer is refused.
    PpuState video_res;
    const auto* video_res_stub =
        guest::services::find_service_stub(0x10560);
    check(video_res_stub != nullptr, "video res stub bound");
    video_res.gpr[3] = 2;  // 720p
    video_res.gpr[4] = 0x28F00;
    video_res.lr = 0x5000;
    if (video_res_stub)
        video_res_stub->call(kernel, video_res, memory);
    check(static_cast<std::int64_t>(video_res.gpr[3]) == 0,
          "cellVideoOutGetResolution 720 ok");
    check(guest_load(memory, 0x28F00, 2).value_or(0) == 1280 &&
              guest_load(memory, 0x28F02, 2).value_or(0) == 720,
          "cellVideoOutGetResolution 720 size");
    video_res.gpr[3] = 1;  // 1080
    if (video_res_stub)
        video_res_stub->call(kernel, video_res, memory);
    check(guest_load(memory, 0x28F00, 2).value_or(0) == 1920 &&
              guest_load(memory, 0x28F02, 2).value_or(0) == 1080,
          "cellVideoOutGetResolution 1080 size");
    video_res.gpr[3] = 99;
    if (video_res_stub)
        video_res_stub->call(kernel, video_res, memory);
    check(static_cast<std::int64_t>(video_res.gpr[3]) < 0,
          "cellVideoOutGetResolution bad id refused");
    video_res.gpr[3] = 2;
    video_res.gpr[4] = 0;
    if (video_res_stub)
        video_res_stub->call(kernel, video_res, memory);
    check(static_cast<std::int64_t>(video_res.gpr[3]) < 0,
          "cellVideoOutGetResolution null refused");

    // cellGcmGetTiledPitchSize(size): identified by
    // recomputing the documented NID hash. Returns by value
    // the smallest valid tiled pitch >= size from the
    // public ps3recomp cellGcmSys table (MIT, reference
    // only); 0 for size 0 or above the largest pitch.
    PpuState tiled_pitch;
    const auto* tiled_pitch_stub =
        guest::services::find_service_stub(0x10580);
    check(tiled_pitch_stub != nullptr, "tiled pitch stub bound");
    tiled_pitch.gpr[3] = 0x1400;
    tiled_pitch.lr = 0x5000;
    if (tiled_pitch_stub)
        tiled_pitch_stub->call(kernel, tiled_pitch, memory);
    check(tiled_pitch.gpr[3] == 0x1400,
          "cellGcmGetTiledPitchSize exact");
    tiled_pitch.gpr[3] = 0x1401;
    if (tiled_pitch_stub)
        tiled_pitch_stub->call(kernel, tiled_pitch, memory);
    check(tiled_pitch.gpr[3] == 0x1800,
          "cellGcmGetTiledPitchSize rounds up");
    tiled_pitch.gpr[3] = 0;
    if (tiled_pitch_stub)
        tiled_pitch_stub->call(kernel, tiled_pitch, memory);
    check(tiled_pitch.gpr[3] == 0,
          "cellGcmGetTiledPitchSize zero");
    tiled_pitch.gpr[3] = 0x10001;
    if (tiled_pitch_stub)
        tiled_pitch_stub->call(kernel, tiled_pitch, memory);
    check(tiled_pitch.gpr[3] == 0,
          "cellGcmGetTiledPitchSize over max");

    // cellVideoOutConfigure(videoOut, config, option,
    // waitForEvent): identified by recomputing the
    // documented NID hash. The 16-byte config record
    // {resolutionId, format, aspect, reserved[9], pitch
    // u32 big-endian} follows the public ps3recomp
    // cellVideoOut header/implementation (MIT, reference
    // only): only the primary output is configurable, the
    // values are recorded in the kernel, and no display
    // hardware is claimed. A null config or a non-primary
    // output is refused.
    PpuState video_cfg;
    const auto* video_cfg_stub =
        guest::services::find_service_stub(0x105A0);
    check(video_cfg_stub != nullptr, "video cfg stub bound");
    for (int i = 0; i < 16; ++i)
        guest_store(memory, 0x29000 + i, 0, 1);
    guest_store(memory, 0x29000, 2, 1);      // 720p
    guest_store(memory, 0x29001, 1, 1);      // X8R8G8B8
    guest_store(memory, 0x29002, 2, 1);      // 16:9
    guest_store(memory, 0x2900C, 0x1400, 4); // pitch
    video_cfg.gpr[3] = 0;  // primary
    video_cfg.gpr[4] = 0x29000;
    video_cfg.gpr[5] = 0;
    video_cfg.gpr[6] = 0;
    video_cfg.lr = 0x5000;
    if (video_cfg_stub)
        video_cfg_stub->call(kernel, video_cfg, memory);
    check(static_cast<std::int64_t>(video_cfg.gpr[3]) == 0,
          "cellVideoOutConfigure primary ok");
    check(kernel.video_out_config().has_value() &&
              kernel.video_out_config()->resolution_id == 2 &&
              kernel.video_out_config()->format == 1 &&
              kernel.video_out_config()->aspect == 2 &&
              kernel.video_out_config()->pitch == 0x1400,
          "cellVideoOutConfigure recorded");
    video_cfg.gpr[3] = 1;  // secondary
    if (video_cfg_stub)
        video_cfg_stub->call(kernel, video_cfg, memory);
    check(static_cast<std::int64_t>(video_cfg.gpr[3]) < 0,
          "cellVideoOutConfigure secondary refused");
    video_cfg.gpr[3] = 0;
    video_cfg.gpr[4] = 0;
    if (video_cfg_stub)
        video_cfg_stub->call(kernel, video_cfg, memory);
    check(static_cast<std::int64_t>(video_cfg.gpr[3]) < 0,
          "cellVideoOutConfigure null refused");

    // cellGcmSetFlipMode(mode) and
    // cellGcmGetConfiguration(config): identified by
    // recomputing the documented NID hashes. Flip mode is
    // recorded in the kernel (void return). The config
    // record {localAddress, ioAddress, localSize, ioSize,
    // memoryFrequency, coreFrequency} u32 big-endian and
    // its values (local base 0xC0000000, local size
    // 0x0F900000, 650/500 MHz; io span from _cellGcmInitBody)
    // follow the public ps3recomp cellGcmSys
    // implementation (MIT, reference only). A null config
    // pointer is refused.
    PpuState flip_mode;
    const auto* flip_mode_stub =
        guest::services::find_service_stub(0x105C0);
    check(flip_mode_stub != nullptr, "flip mode stub bound");
    flip_mode.gpr[3] = 1;
    flip_mode.lr = 0x5000;
    if (flip_mode_stub)
        flip_mode_stub->call(kernel, flip_mode, memory);
    check(kernel.gcm_flip_mode() == 1,
          "cellGcmSetFlipMode recorded");
    PpuState gcm_cfg;
    const auto* gcm_cfg_stub =
        guest::services::find_service_stub(0x105E0);
    check(gcm_cfg_stub != nullptr, "gcm cfg stub bound");
    gcm_cfg.gpr[3] = 0x29100;
    gcm_cfg.lr = 0x5000;
    if (gcm_cfg_stub) gcm_cfg_stub->call(kernel, gcm_cfg, memory);
    check(static_cast<std::int64_t>(gcm_cfg.gpr[3]) == 0,
          "cellGcmGetConfiguration ok");
    check(guest_load(memory, 0x29100, 4).value_or(0) ==
                  0xC0000000u &&
              guest_load(memory, 0x29104, 4).value_or(0) ==
                  0x30000 &&
              guest_load(memory, 0x29108, 4).value_or(0) ==
                  0x0F900000u &&
              guest_load(memory, 0x2910C, 4).value_or(0) ==
                  0x100000 &&
              guest_load(memory, 0x29110, 4).value_or(0) ==
                  650000000u &&
              guest_load(memory, 0x29114, 4).value_or(0) ==
                  500000000u,
          "cellGcmGetConfiguration values");
    gcm_cfg.gpr[3] = 0;
    if (gcm_cfg_stub) gcm_cfg_stub->call(kernel, gcm_cfg, memory);
    check(static_cast<std::int64_t>(gcm_cfg.gpr[3]) < 0,
          "cellGcmGetConfiguration null refused");

    // cellGcmAddressToOffset(address, offset): identified
    // by recomputing the documented NID hash. Documented
    // conversions from the public ps3recomp cellGcmSys
    // implementation (MIT, reference only): an address in
    // RSX local memory (base 0xC0000000, size 0x0F900000)
    // converts to address-base, and an address in the IO
    // region recorded by _cellGcmInitBody converts to
    // address-ioAddress, written big-endian through the
    // out-pointer. Anything else (no mapping model yet)
    // or a null out-pointer is refused, not auto-mapped.
    PpuState addr_off;
    const auto* addr_off_stub =
        guest::services::find_service_stub(0x10600);
    check(addr_off_stub != nullptr, "addr off stub bound");
    addr_off.gpr[3] = 0xC0001000u;
    addr_off.gpr[4] = 0x29200;
    addr_off.lr = 0x5000;
    if (addr_off_stub) addr_off_stub->call(kernel, addr_off, memory);
    check(static_cast<std::int64_t>(addr_off.gpr[3]) == 0 &&
              guest_load(memory, 0x29200, 4).value_or(99) ==
                  0x1000,
          "cellGcmAddressToOffset local");
    addr_off.gpr[3] = 0x31000;  // inside test IO region
    if (addr_off_stub) addr_off_stub->call(kernel, addr_off, memory);
    check(static_cast<std::int64_t>(addr_off.gpr[3]) == 0 &&
              guest_load(memory, 0x29200, 4).value_or(99) ==
                  0x1000,
          "cellGcmAddressToOffset io");
    addr_off.gpr[3] = 0x500000;
    if (addr_off_stub) addr_off_stub->call(kernel, addr_off, memory);
    check(static_cast<std::int64_t>(addr_off.gpr[3]) < 0,
          "cellGcmAddressToOffset unmapped refused");
    addr_off.gpr[3] = 0xC0001000u;
    addr_off.gpr[4] = 0;
    if (addr_off_stub) addr_off_stub->call(kernel, addr_off, memory);
    check(static_cast<std::int64_t>(addr_off.gpr[3]) < 0,
          "cellGcmAddressToOffset null refused");

    // cellGcmSetTile(index, location, offset, size, pitch,
    // comp, base, bank) and cellGcmSetDisplayBuffer(id,
    // offset, pitch, width, height): identified by
    // recomputing the documented NID hash; bounds and
    // recorded state follow the public ps3recomp cellGcmSys
    // implementation (MIT, reference only): tile index < 15,
    // display buffer id < 8, out-of-range is refused.
    PpuState tile;
    const auto* tile_stub =
        guest::services::find_service_stub(0x10620);
    check(tile_stub != nullptr, "set tile stub bound");
    tile.gpr[3] = 0; tile.gpr[4] = 0; tile.gpr[5] = 0;
    tile.gpr[6] = 0x100000; tile.gpr[7] = 0x1400;
    tile.gpr[8] = 0; tile.gpr[9] = 0; tile.gpr[10] = 0;
    tile.lr = 0x5000;
    if (tile_stub) tile_stub->call(kernel, tile, memory);
    check(static_cast<std::int64_t>(tile.gpr[3]) == 0,
          "cellGcmSetTile ok");
    tile.gpr[3] = 15;
    if (tile_stub) tile_stub->call(kernel, tile, memory);
    check(static_cast<std::int64_t>(tile.gpr[3]) < 0,
          "cellGcmSetTile index refused");
    PpuState disp;
    const auto* disp_stub =
        guest::services::find_service_stub(0x10640);
    check(disp_stub != nullptr, "set display stub bound");
    disp.gpr[3] = 0; disp.gpr[4] = 0; disp.gpr[5] = 0x1400;
    disp.gpr[6] = 1280; disp.gpr[7] = 720;
    disp.lr = 0x5000;
    if (disp_stub) disp_stub->call(kernel, disp, memory);
    check(static_cast<std::int64_t>(disp.gpr[3]) == 0,
          "cellGcmSetDisplayBuffer ok");
    disp.gpr[3] = 8;
    if (disp_stub) disp_stub->call(kernel, disp, memory);
    check(static_cast<std::int64_t>(disp.gpr[3]) < 0,
          "cellGcmSetDisplayBuffer id refused");

    // cellGcmGetLabelAddress(index): identified by
    // recomputing the documented NID hash. Returns a guest
    // address into a 256-label window, 16-byte spaced, per
    // the public ps3recomp cellGcmSys implementation (MIT,
    // reference only); the guest polls/writes labels there.
    PpuState label;
    const auto* label_stub =
        guest::services::find_service_stub(0x10660);
    check(label_stub != nullptr, "get label stub bound");
    label.gpr[3] = 64;
    label.lr = 0x5000;
    if (label_stub) label_stub->call(kernel, label, memory);
    const std::uint64_t label64 = label.gpr[3];
    check(label64 != 0 &&
              static_cast<std::int64_t>(label64) > 0,
          "cellGcmGetLabelAddress returns address");
    label.gpr[3] = 65;
    if (label_stub) label_stub->call(kernel, label, memory);
    check(label.gpr[3] == label64 + 16,
          "cellGcmGetLabelAddress stride 16");
    check(guest_store(memory, label64, 2, 4) &&
              guest_load(memory, label64, 4).value_or(99) == 2,
          "label slot writable");

    // cellGcmSetVBlankHandler(handler) and
    // cellGcmSetDebugOutputLevel(level): identified by
    // recomputing the documented NID hash; both void and
    // recorded, per the public ps3recomp cellGcmSys
    // implementation (MIT, reference only). No vblank
    // delivery is claimed yet.
    PpuState vblank;
    const auto* vblank_stub =
        guest::services::find_service_stub(0x10680);
    check(vblank_stub != nullptr, "vblank stub bound");
    vblank.gpr[3] = 0x12340;
    vblank.lr = 0x5000;
    if (vblank_stub) vblank_stub->call(kernel, vblank, memory);
    check(static_cast<std::int64_t>(vblank.gpr[3]) == 0,
          "cellGcmSetVBlankHandler ok");
    PpuState debug_level;
    const auto* debug_stub =
        guest::services::find_service_stub(0x106A0);
    check(debug_stub != nullptr, "debug level stub bound");
    debug_level.gpr[3] = 2;
    debug_level.lr = 0x5000;
    if (debug_stub) debug_stub->call(kernel, debug_level, memory);
    check(static_cast<std::int64_t>(debug_level.gpr[3]) == 0,
          "cellGcmSetDebugOutputLevel ok");

    // sceNp2Init(poolSize, pool) and
    // sceNpManagerRegisterCallback(callback, arg):
    // identified by recomputing the documented NID hash;
    // signatures and init/record behaviour follow the
    // public ps3recomp sceNp implementation (MIT,
    // reference only). No online/sign-in is claimed.
    PpuState np_init;
    const auto* np_init_stub =
        guest::services::find_service_stub(0x106C0);
    check(np_init_stub != nullptr, "np2 init stub bound");
    np_init.gpr[3] = 0x20000;
    np_init.gpr[4] = 0x29300;
    np_init.lr = 0x5000;
    if (np_init_stub) np_init_stub->call(kernel, np_init, memory);
    check(static_cast<std::int64_t>(np_init.gpr[3]) == 0,
          "sceNp2Init ok");
    PpuState np_cb;
    const auto* np_cb_stub =
        guest::services::find_service_stub(0x106E0);
    check(np_cb_stub != nullptr, "np callback stub bound");
    np_cb.gpr[3] = 0x12340;
    np_cb.gpr[4] = 0x29400;
    np_cb.lr = 0x5000;
    if (np_cb_stub) np_cb_stub->call(kernel, np_cb, memory);
    check(static_cast<std::int64_t>(np_cb.gpr[3]) == 0,
          "sceNpManagerRegisterCallback ok");

    // _sys_process_atexitspawn / _sys_process_at_Exitspawn
    // (handler descriptor): identified by recomputing the
    // documented NID hash. The handler is recorded; no exit
    // delivery is claimed yet. A null handler is refused.
    for (const std::uint64_t entry : {0x10700ull, 0x10720ull}) {
        PpuState spawn;
        const auto* spawn_stub =
            guest::services::find_service_stub(entry);
        check(spawn_stub != nullptr, "atexitspawn stub bound");
        spawn.gpr[3] = 0x29500;
        spawn.gpr[4] = 0;
        spawn.lr = 0x5000;
        if (spawn_stub) spawn_stub->call(kernel, spawn, memory);
        check(static_cast<std::int64_t>(spawn.gpr[3]) == 0,
              "atexitspawn ok");
        spawn.gpr[3] = 0;
        if (spawn_stub) spawn_stub->call(kernel, spawn, memory);
        check(static_cast<std::int64_t>(spawn.gpr[3]) < 0,
              "atexitspawn null refused");
    }

    // cellGameContentErrorDialog(type, errNeedSizeKB,
    // dirName): identified by recomputing the documented
    // NID hash; signature from the public ps3recomp
    // cellGame header (MIT, reference only). Recorded and
    // returns ok; no dialog is claimed. A null dirName is
    // accepted, as the guest passes one.
    PpuState dialog;
    const auto* dialog_stub =
        guest::services::find_service_stub(0x10760);
    check(dialog_stub != nullptr, "content dialog stub bound");
    dialog.gpr[3] = 101;
    dialog.gpr[4] = 0;
    dialog.gpr[5] = 0;
    dialog.lr = 0x5000;
    if (dialog_stub) dialog_stub->call(kernel, dialog, memory);
    check(static_cast<std::int64_t>(dialog.gpr[3]) == 0,
          "cellGameContentErrorDialog ok");

    // cellFsSdataOpen(path, flags, fd, arg, size):
    // identified by recomputing the documented NID hash;
    // same shape as cellFsOpen, read-only only. An
    // existing file opens, a missing one is CELL_ENOENT,
    // write flags are refused. No SDATA unpack claimed.
    PpuState sdata;
    const auto* sdata_stub =
        guest::services::find_service_stub(0x10780);
    check(sdata_stub != nullptr, "sdata open stub bound");
    std::memcpy(memory.data(0x29520), "/guest.txt", 11);
    guest_store(memory, 0x29540, 0xFFFFFFFFu, 4);
    sdata.gpr[3] = 0x29520;
    sdata.gpr[4] = 0;
    sdata.gpr[5] = 0x29540;
    sdata.gpr[6] = 0;
    sdata.gpr[7] = 0;
    sdata.lr = 0x5000;
    if (sdata_stub) sdata_stub->call(kernel, sdata, memory);
    check(static_cast<std::int64_t>(sdata.gpr[3]) == 0,
          "cellFsSdataOpen existing ok");
    const std::uint64_t sdata_fd =
        guest_load(memory, 0x29540, 4).value_or(0xFFFFFFFFu);
    check(sdata_fd != 0xFFFFFFFFu, "cellFsSdataOpen fd written");
    std::memcpy(memory.data(0x29520), "/missing.bin", 13);
    sdata.gpr[3] = 0x29520;
    if (sdata_stub) sdata_stub->call(kernel, sdata, memory);
    check(static_cast<std::uint32_t>(sdata.gpr[3]) == 0x80010006u,
          "cellFsSdataOpen missing enoent");
    std::memcpy(memory.data(0x29520), "/guest.txt", 11);
    sdata.gpr[3] = 0x29520;
    sdata.gpr[4] = 1;
    if (sdata_stub) sdata_stub->call(kernel, sdata, memory);
    check(static_cast<std::int64_t>(sdata.gpr[3]) < 0,
          "cellFsSdataOpen write refused");

    // cellFsClose(fd): identified by recomputing the
    // documented NID hash. Closing an open descriptor is
    // ok; closing it again is CELL_EBADF (0x8001002a).
    PpuState fs_close;
    const auto* fs_close_stub =
        guest::services::find_service_stub(0x10820);
    check(fs_close_stub != nullptr, "cellFsClose stub bound");
    fs_close.gpr[3] = sdata_fd;
    fs_close.lr = 0x5000;
    if (fs_close_stub) fs_close_stub->call(kernel, fs_close, memory);
    check(static_cast<std::int64_t>(fs_close.gpr[3]) == 0,
          "cellFsClose ok");
    fs_close.gpr[3] = sdata_fd;
    if (fs_close_stub) fs_close_stub->call(kernel, fs_close, memory);
    check(static_cast<std::uint32_t>(fs_close.gpr[3]) == 0x8001002au,
          "cellFsClose again ebadf");

    // sceNpDrmIsAvailable(klicensee, path): identified by
    // recomputing the documented NID hash; signature from
    // the public ps3recomp sceNp header (MIT, reference
    // only). Availability is ok for the user's own data;
    // no decryption is claimed and the licence bytes are
    // never recorded. Null arguments are refused.
    PpuState drm;
    const auto* drm_stub =
        guest::services::find_service_stub(0x10840);
    check(drm_stub != nullptr, "drm available stub bound");
    std::memcpy(memory.data(0x29560), "/guest.txt", 11);
    drm.gpr[3] = 0x29580;
    drm.gpr[4] = 0x29560;
    drm.lr = 0x5000;
    if (drm_stub) drm_stub->call(kernel, drm, memory);
    check(static_cast<std::int64_t>(drm.gpr[3]) == 0,
          "sceNpDrmIsAvailable ok");
    drm.gpr[3] = 0;
    if (drm_stub) drm_stub->call(kernel, drm, memory);
    check(static_cast<std::int64_t>(drm.gpr[3]) < 0,
          "sceNpDrmIsAvailable null refused");

    // cellFsMkdir(path, mode), cellFsOpendir(path, fd),
    // cellFsReaddir(fd, entry, nread), cellFsClosedir(fd):
    // identified by recomputing the documented NID hash;
    // signatures from the public ps3recomp cellFs header
    // (MIT, reference only). A created directory can be
    // opened, reads as empty (nread 0), and closes; a
    // second mkdir is CELL_EEXIST (0x80010014) and opening
    // a missing directory is CELL_ENOENT.
    PpuState mkdir_state;
    const auto* mkdir_stub =
        guest::services::find_service_stub(0x107A0);
    check(mkdir_stub != nullptr, "cellFsMkdir stub bound");
    std::memcpy(memory.data(0x295A0), "/save", 6);
    mkdir_state.gpr[3] = 0x295A0;
    mkdir_state.gpr[4] = 0755;
    mkdir_state.lr = 0x5000;
    if (mkdir_stub) mkdir_stub->call(kernel, mkdir_state, memory);
    check(static_cast<std::int64_t>(mkdir_state.gpr[3]) == 0,
          "cellFsMkdir ok");
    mkdir_state.gpr[3] = 0x295A0;
    if (mkdir_stub) mkdir_stub->call(kernel, mkdir_state, memory);
    check(static_cast<std::uint32_t>(mkdir_state.gpr[3]) ==
              0x80010014u,
          "cellFsMkdir again eexist");
    PpuState opendir_state;
    const auto* opendir_stub =
        guest::services::find_service_stub(0x107C0);
    check(opendir_stub != nullptr, "cellFsOpendir stub bound");
    guest_store(memory, 0x295C0, 0xFFFFFFFFu, 4);
    opendir_state.gpr[3] = 0x295A0;
    opendir_state.gpr[4] = 0x295C0;
    opendir_state.lr = 0x5000;
    if (opendir_stub)
        opendir_stub->call(kernel, opendir_state, memory);
    check(static_cast<std::int64_t>(opendir_state.gpr[3]) == 0,
          "cellFsOpendir created ok");
    const std::uint64_t dir_fd =
        guest_load(memory, 0x295C0, 4).value_or(0xFFFFFFFFu);
    check(dir_fd != 0xFFFFFFFFu, "cellFsOpendir fd written");
    std::memcpy(memory.data(0x295A0), "/nope", 6);
    opendir_state.gpr[3] = 0x295A0;
    if (opendir_stub)
        opendir_stub->call(kernel, opendir_state, memory);
    check(static_cast<std::uint32_t>(opendir_state.gpr[3]) ==
              0x80010006u,
          "cellFsOpendir missing enoent");
    PpuState readdir_state;
    const auto* readdir_stub =
        guest::services::find_service_stub(0x107E0);
    check(readdir_stub != nullptr, "cellFsReaddir stub bound");
    guest_store(memory, 0x29600, 99, 8);
    readdir_state.gpr[3] = dir_fd;
    readdir_state.gpr[4] = 0x29700;
    readdir_state.gpr[5] = 0x29600;
    readdir_state.lr = 0x5000;
    if (readdir_stub)
        readdir_stub->call(kernel, readdir_state, memory);
    check(static_cast<std::int64_t>(readdir_state.gpr[3]) == 0 &&
              guest_load(memory, 0x29600, 8).value_or(99) == 0,
          "cellFsReaddir empty");
    PpuState closedir_state;
    const auto* closedir_stub =
        guest::services::find_service_stub(0x10800);
    check(closedir_stub != nullptr, "cellFsClosedir stub bound");
    closedir_state.gpr[3] = dir_fd;
    closedir_state.lr = 0x5000;
    if (closedir_stub)
        closedir_stub->call(kernel, closedir_state, memory);
    check(static_cast<std::int64_t>(closedir_state.gpr[3]) == 0,
          "cellFsClosedir ok");
    closedir_state.gpr[3] = dir_fd;
    if (closedir_stub)
        closedir_stub->call(kernel, closedir_state, memory);
    check(static_cast<std::uint32_t>(closedir_state.gpr[3]) ==
              0x8001002au,
          "cellFsClosedir again ebadf");

    // sceNp2Term(void): identified by recomputing the
    // documented NID hash; NP teardown counterpart of
    // sceNp2Init, recorded only.
    PpuState np_term;
    const auto* np_term_stub =
        guest::services::find_service_stub(0x10860);
    check(np_term_stub != nullptr, "np2 term stub bound");
    np_term.lr = 0x5000;
    if (np_term_stub) np_term_stub->call(kernel, np_term, memory);
    check(static_cast<std::int64_t>(np_term.gpr[3]) == 0,
          "sceNp2Term ok");

    // sys_process_exit(exitcode): identified by
    // recomputing the documented NID hash; void and does
    // not return, so lr is cleared and the code recorded.
    PpuState proc_exit;
    const auto* proc_exit_stub =
        guest::services::find_service_stub(0x10740);
    check(proc_exit_stub != nullptr, "process exit stub bound");
    proc_exit.gpr[3] = 0;
    proc_exit.lr = 0x5000;
    if (proc_exit_stub)
        proc_exit_stub->call(kernel, proc_exit, memory);
    check(proc_exit.pc == 0, "sys_process_exit does not return");


    // Refused boot services identified from the public NID
    // table and verified by recomputing the documented hash:
    // sys_net_free_thread_context, cellMsgDialogOpenErrorCode,
    // cellFsGetFreeSize, sys_crash_dump_set_user_log_area,
    // sceNpTrophyGetRequiredDiskSpace.
    {
        PpuState st; st.lr = 0x5000;
        const auto* stub = guest::services::find_service_stub(0x10900);
        check(stub != nullptr, "net free ctx stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "sys_net_free_thread_context ok");
    }
    {
        PpuState st; st.lr = 0x5000; st.gpr[3] = 0x80010006;
        const auto* stub = guest::services::find_service_stub(0x10920);
        check(stub != nullptr, "msg dialog stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "cellMsgDialogOpenErrorCode ok");
    }
    {
        const std::uint64_t path = 0x22000;
        std::memcpy(memory.data(path), "/dev_hdd0", 10);
        guest_store(memory, 0x22100, 0, 4);
        guest_store(memory, 0x22108, 0, 8);
        PpuState st; st.lr = 0x5000;
        st.gpr[3] = path; st.gpr[4] = 0x22100; st.gpr[5] = 0x22108;
        const auto* stub = guest::services::find_service_stub(0x10940);
        check(stub != nullptr, "free size stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "cellFsGetFreeSize ok");
        check(guest_load(memory, 0x22100, 4).value_or(0) == 4096,
              "cellFsGetFreeSize block size");
        check(guest_load(memory, 0x22108, 8).value_or(0) > 0,
              "cellFsGetFreeSize block count");
        PpuState bad; bad.lr = 0x5000;
        const auto* stub2 = guest::services::find_service_stub(0x10940);
        if (stub2) stub2->call(kernel, bad, memory);
        check(static_cast<std::uint32_t>(bad.gpr[3]) == 0x80010002u,
              "cellFsGetFreeSize null einval");
    }
    {
        PpuState st; st.lr = 0x5000; st.gpr[3] = 0x22200; st.gpr[4] = 4096;
        const auto* stub = guest::services::find_service_stub(0x10960);
        check(stub != nullptr, "crash dump stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "sys_crash_dump_set_user_log_area ok");
    }
    {
        guest_store(memory, 0x22300, 12345, 8);
        PpuState st; st.lr = 0x5000;
        st.gpr[3] = 1; st.gpr[4] = 1; st.gpr[5] = 0x22300;
        const auto* stub = guest::services::find_service_stub(0x10980);
        check(stub != nullptr, "trophy space stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "sceNpTrophyGetRequiredDiskSpace ok");
        check(guest_load(memory, 0x22300, 8).value_or(1) == 0,
              "trophy required space zero");
    }


    {
        PpuState st; st.lr = 0x5000; st.gpr[3] = 0x22400; st.gpr[4] = 0;
        const auto* stub = guest::services::find_service_stub(0x109A0);
        check(stub != nullptr, "flip command stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::int64_t>(st.gpr[3]) == 0,
              "_cellGcmSetFlipCommand ok");
    }
    {
        // cellMouseGetInfo(info): no mouse library is
        // initialised in this runtime, so the documented
        // CELL_MOUSE_ERROR_UNINITIALIZED is returned and the
        // record is left untouched.
        guest_store(memory, 0x22500, 0x11223344, 4);
        PpuState st; st.lr = 0x5000; st.gpr[3] = 0x22500;
        const auto* stub = guest::services::find_service_stub(0x109C0);
        check(stub != nullptr, "mouse info stub bound");
        if (stub) stub->call(kernel, st, memory);
        check(static_cast<std::uint32_t>(st.gpr[3]) == 0x80121204u,
              "cellMouseGetInfo uninitialized");
        check(guest_load(memory, 0x22500, 4).value_or(0) == 0x11223344,
              "cellMouseGetInfo record untouched");
    }


    PpuState unknown;
    unknown.gpr[11] = 4242;
    guest::services::handle_syscall(kernel, unknown, memory);
    check(unknown.trapped, "unknown syscall traps");
    check(std::strcmp(unknown.trap_reason, "syscall") == 0,
          "unknown syscall named");

    std::printf(failures ? "FAILURES %d\n" : "ALL OK\n", failures);
    // Syscall 47: sys_ppu_thread_set_priority(thread_id, priority)
    // records the priority on a known guest thread; unknown thread
    // or out-of-range priority is einval.
    const std::uint32_t prio_tid = kernel.create_guest_thread(PpuState{});
    PpuState prio;
    prio.gpr[11] = 47;
    prio.gpr[3] = prio_tid;
    prio.gpr[4] = 1000;
    guest::services::handle_syscall(kernel, prio, memory);
    check(static_cast<std::int64_t>(prio.gpr[3]) == 0, "syscall 47 ok");
    check(!prio.trapped, "syscall 47 no trap");
    check(kernel.find_guest_thread(prio_tid)->priority == 1000,
          "syscall 47 priority recorded");
    PpuState prio_bad;
    prio_bad.gpr[11] = 47;
    prio_bad.gpr[3] = 0xffffff;
    prio_bad.gpr[4] = 1000;
    guest::services::handle_syscall(kernel, prio_bad, memory);
    check(static_cast<std::uint32_t>(prio_bad.gpr[3]) == 0x80010002u,
          "syscall 47 unknown thread einval");

    return failures ? 1 : 0;
}
"""


class BootServicesTest(unittest.TestCase):
    def test_boot_services_synthetic(self):
        imports = [{
            "library": "sysPrxForUser",
            "num_func": 12,
            "func_nids": [0x744680A2, 0x2F85C0EF, 0x8461E528,
                          0x1573DC3F, 0x1BC200F4, 0x350D454E, 0x24A1EA07, 0xAFF080A4, 0xC3476D0C, 0x2C847572, 0x96328741, 0xE6F2C1E7],
            "func_entries": [0x10100, 0x10120, 0x10140, 0x10160,
                             0x10180, 0x101A0, 0x10200, 0x10220, 0x10280, 0x10700, 0x10720, 0x10740],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellSysutil",
            "num_func": 7,
            "func_nids": [0x9D98AFA0, 0x189A74DA, 0x1E7BFF94, 0x40E895D3, 0x887572D5, 0xE558748D, 0x0BAE8772],
            "func_entries": [0x101C0, 0x101E0, 0x104A0, 0x10500, 0x10540, 0x10560, 0x105A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellSysmodule",
            "num_func": 3,
            "func_nids": [0x5A59E258, 0x32267A31, 0x63FF6FF9],
            "func_entries": [0x10240, 0x10260, 0x10300],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_net",
            "num_func": 1,
            "func_nids": [0x139A9E9B],
            "func_entries": [0x102A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellNetCtl",
            "num_func": 2,
            "func_nids": [0xBD5A59FC, 0x8B3EBA69],
            "func_entries": [0x102C0, 0x102E0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellUserInfo",
            "num_func": 1,
            "func_nids": [0xC55E338B],
            "func_entries": [0x10320],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sceNpTrophy",
            "num_func": 6,
            "func_nids": [0x39567781, 0xA7FABF4D, 0xE3BF9A28, 0x1C25470D, 0x3741ECC7, 0x623CD2DC],
            "func_entries": [0x10340, 0x10360, 0x10380, 0x103A0, 0x103C0, 0x10400],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_fs",
            "num_func": 10,
            "func_nids": [0x7DE6DCED, 0x718BF5F8, 0xB1840B53, 0xBA901FE6, 0x3F61245C, 0x5C74903D, 0xFF42DCC3, 0x2CB51F0D, 0xA397D042, 0x4D5FF8E2],
            "func_entries": [0x104C0, 0x104E0, 0x10780, 0x107A0, 0x107C0, 0x107E0, 0x10800, 0x10820, 0x10880, 0x108A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellGcmSys",
            "num_func": 10,
            "func_nids": [0x15BAE46B, 0x055BD74D, 0x4AE8D215, 0xE315A0B2, 0x21AC3697, 0xD0B1D189, 0xA53D12AE, 0xF80196C1, 0xA91B0402, 0x51C9D62B],
            "func_entries": [0x10520, 0x10580, 0x105C0, 0x105E0, 0x10600, 0x10620, 0x10640, 0x10660, 0x10680, 0x106A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sceNp2",
            "num_func": 2,
            "func_nids": [0x41251F74, 0xAADB7C12],
            "func_entries": [0x106C0, 0x10860],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sceNp",
            "num_func": 2,
            "func_nids": [0xE7DCD3B4, 0xAD218FAF],
            "func_entries": [0x106E0, 0x10840],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellGame",
            "num_func": 6,
            "func_nids": [0xF52639EA, 0x3A5D726A, 0xB7A45CAF, 0x70ACEC67, 0xDB9819F3, 0xB0A1F8C6],
            "func_entries": [0x103E0, 0x10420, 0x10440, 0x10460, 0x10480, 0x10760],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_net",
            "num_func": 1,
            "func_nids": [0xFDB8F926],
            "func_entries": [0x10900],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellSysutil",
            "num_func": 1,
            "func_nids": [0x3E22CB4B],
            "func_entries": [0x10920],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_fs",
            "num_func": 1,
            "func_nids": [0xAA3B4BCD],
            "func_entries": [0x10940],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_crashdump",
            "num_func": 1,
            "func_nids": [0xB20F87B3],
            "func_entries": [0x10960],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sceNpTrophy",
            "num_func": 1,
            "func_nids": [0x370136FE],
            "func_entries": [0x10980],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "cellGcmSys",
            "num_func": 1,
            "func_nids": [0x21397818],
            "func_entries": [0x109A0],
            "num_var": 0, "var_nids": [], "var_entries": [],
            "num_tls": 0, "tls_nids": [], "tls_entries": [],
        }, {
            "library": "sys_io",
            "num_func": 1,
            "func_nids": [0x5BAF30FB],
            "func_entries": [0x109C0],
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
        # A blocking syscall yields cooperatively: the chunk
        # must return at the sc so the wait is retried on
        # resume instead of the guest seeing a spurious error.
        self.assertIn("if (s.yielded) return;", joined)


if __name__ == "__main__":
    unittest.main()
