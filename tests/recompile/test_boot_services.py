"""Boot services in real request order: synthetic tests.

Covers sys_initialize_tls and sys_lwmutex_create (sysPrxForUser,
identified by the documented NID hash), syscall 988 through the
lifted sc instruction, and named refusal of unknown syscalls.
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
    GuestMemory memory(1u << 20);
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

    // Syscall 352: user memory size {u32 total, u32 available}.
    PpuState mem_info;
    mem_info.gpr[11] = 352;
    mem_info.gpr[3] = 0x24000;
    guest::services::handle_syscall(kernel, mem_info, memory);
    check(static_cast<std::int64_t>(mem_info.gpr[3]) == 0,
          "syscall 352 ok");
    check(guest_load(memory, 0x24000, 4).value_or(0) == (1u << 20),
          "syscall 352 total is arena capacity");
    const std::uint64_t avail =
        guest_load(memory, 0x24004, 4).value_or(0);
    check(avail > 0 && avail < (1u << 20), "syscall 352 available");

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
            "num_func": 2,
            "func_nids": [0x744680A2, 0x2F85C0EF],
            "func_entries": [0x10100, 0x10120],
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
