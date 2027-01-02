"""Synthetic PRX import service stubs.

Import tables shaped like tools/elf/prx.py output become C++ stubs
keyed only by library name and numeric NID. A registered runtime
service passes through; a missing or unknown-library service is
refused by that exact key, returns an error to the guest state, and
does not trap or silently stop the program. No game data.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

import service_stubs  # noqa: E402


def library(name="cellSynthetic", funcs=((0xAAAAAAAA, 0x10100),),
            variables=(), tls=()):
    return {
        "library": name,
        "version": 1,
        "attribute": 0,
        "num_func": len(funcs),
        "num_var": len(variables),
        "num_tls": len(tls),
        "func_nids": [nid for nid, _ in funcs],
        "func_entries": [entry for _, entry in funcs],
        "var_nids": [nid for nid, _ in variables],
        "var_entries": [entry for _, entry in variables],
        "tls_nids": [nid for nid, _ in tls],
        "tls_entries": [entry for _, entry in tls],
    }


def run_generated(result, body):
    main = f"""
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>
#include "counters/counters.hpp"
#include "guest/ppu_state.hpp"
#include "kernel/kernel.hpp"
#include "kernel/log.hpp"
#include "platform/platform.hpp"
#include "services/service_stubs.hpp"

namespace {{
class FakePlatform final : public lbp3::Platform {{
public:
    std::optional<std::vector<std::uint8_t>> read_file(
        const std::string&) override {{ return std::nullopt; }}
    bool write_file(const std::string&,
                    const std::vector<std::uint8_t>&) override {{
        return false;
    }}
    std::uint64_t now_ms() override {{ return 0; }}
    void sleep_ms(std::uint32_t) override {{}}
    lbp3::PadState poll_pad() override {{ return {{}}; }}
    const char* name() const override {{ return "fake"; }}
}};
}} // namespace

int main() {{
    FakePlatform platform;
    lbp3::Log log;
    lbp3::Counters counters;
    lbp3::Kernel kernel(platform, log, counters);
    lbp3::PpuState state;
    lbp3::GuestMemory memory(1u << 20);
    state.lr = 0x20000;
{body}
    std::printf("r3=%lld pc=%llu trapped=%d refusals=%llu\\n",
                static_cast<long long>(
                    static_cast<std::int64_t>(state.gpr[3])),
                static_cast<unsigned long long>(state.pc),
                state.trapped ? 1 : 0,
                static_cast<unsigned long long>(
                    counters.service_refusals));
    for (const std::string& line : log.lines()) {{
        std::printf("log=%s\\n", line.c_str());
    }}
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "service_stubs.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(result["source"])
        with open(main_path, "w") as f:
            f.write(main)
        engine = os.path.join(ROOT, "engine")
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             "-I", engine, gen, main_path,
             os.path.join(engine, "counters", "counters.cpp"),
             os.path.join(engine, "guest", "guest_memory.cpp"),
             os.path.join(engine, "kernel", "kernel.cpp"),
             os.path.join(engine, "kernel", "log.cpp"),
             "-o", exe], check=True, capture_output=True, text=True)
        return subprocess.run([exe], check=True, capture_output=True,
                              text=True).stdout


class ServiceStubTests(unittest.TestCase):
    def test_valid_import_and_implemented_service_passes(self):
        result = service_stubs.generate_service_stubs([
            library(
                funcs=((0xAAAAAAAA, 0x10100), (0xBBBBBBBB, 0x10110)),
                variables=((0xCCCCCCCC, 0x10200),),
                tls=((0xDDDDDDDD, 0x10300),)),
        ])
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["stubs"]), 2)
        self.assertEqual(len(result["bindings"]), 2)
        self.assertEqual(
            [(item["kind"], item["nid"])
             for item in result["unsupported"]],
            [("variable", 0xCCCCCCCC), ("tls", 0xDDDDDDDD)])
        self.assertIn('"cellSynthetic:0xaaaaaaaa"', result["source"])
        self.assertIn('"cellSynthetic:0xbbbbbbbb"', result["source"])

        out = run_generated(result, """
    kernel.register_service("cellSynthetic:0xaaaaaaaa",
                            [] { return 7; });
    const auto* stub =
        lbp3::guest::services::find_service_stub(0x10100);
    std::printf("found=%d unsupported=%zu\\n", stub != nullptr ? 1 : 0,
                lbp3::guest::services::kUnsupportedImportCount);
    if (stub != nullptr) stub->call(kernel, state, memory);
""")
        self.assertIn("found=1 unsupported=2", out)
        self.assertIn("r3=7 pc=131072 trapped=0 refusals=0", out)

    def test_missing_service_refused_by_library_and_nid(self):
        result = service_stubs.generate_service_stubs([library()])
        self.assertEqual(result["errors"], [])

        out = run_generated(result, """
    const auto* stub =
        lbp3::guest::services::find_service_stub(0x10100);
    if (stub != nullptr) stub->call(kernel, state, memory);
""")
        self.assertIn("r3=-1 pc=131072 trapped=0 refusals=1", out)
        self.assertIn(
            'event=service_refused detail="cellSynthetic:0xaaaaaaaa '
            'reason=not_implemented"', out)

    def test_unknown_library_refused_and_unnamed_library_rejected(self):
        result = service_stubs.generate_service_stubs([
            library(name="cellUnknown", funcs=((0x12345678, 0x10400),)),
        ])
        self.assertEqual(result["errors"], [])
        out = run_generated(result, """
    const auto* stub =
        lbp3::guest::services::find_service_stub(0x10400);
    if (stub != nullptr) stub->call(kernel, state, memory);
""")
        self.assertIn("r3=-1 pc=131072 trapped=0 refusals=1", out)
        self.assertIn(
            'event=service_refused detail="cellUnknown:0x12345678 '
            'reason=not_implemented"', out)

        unnamed = service_stubs.generate_service_stubs([
            library(name="", funcs=((0x12345678, 0x10400),)),
        ])
        self.assertIsNone(unnamed["source"])
        self.assertTrue(any("unknown library" in error
                            and "0x12345678" in error
                            for error in unnamed["errors"]))

    def test_duplicate_import_one_stub_two_entry_bindings(self):
        result = service_stubs.generate_service_stubs([
            library(funcs=((0xAAAAAAAA, 0x10100),
                           (0xAAAAAAAA, 0x10120),
                           (0xAAAAAAAA, 0x10100))),
        ])
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["stubs"]), 1)
        self.assertEqual(len(result["bindings"]), 2)
        self.assertEqual(result["duplicates"], [{
            "library": "cellSynthetic",
            "nid": 0xAAAAAAAA,
            "service": "cellSynthetic:0xaaaaaaaa",
            "count": 3,
        }])
        symbol = result["stubs"][0]["symbol"]
        self.assertEqual(
            result["source"].count(
                f"std::int64_t {symbol}(Kernel& kernel"), 1)

        out = run_generated(result, """
    const auto* first =
        lbp3::guest::services::find_service_stub(0x10100);
    const auto* second =
        lbp3::guest::services::find_service_stub(0x10120);
    std::printf("same=%d\\n",
                first != nullptr && second != nullptr &&
                        first->call == second->call
                    ? 1 : 0);
    if (second != nullptr) second->call(kernel, state, memory);
""")
        self.assertIn("same=1", out)
        self.assertIn("r3=-1 pc=131072 trapped=0 refusals=1", out)

    def test_malformed_import_tables_named_without_source(self):
        cases = []

        short_nids = library(funcs=((0xAAAAAAAA, 0x10100),
                                    (0xBBBBBBBB, 0x10110)))
        short_nids["func_nids"] = [0xAAAAAAAA]
        cases.append((short_nids, "function NID count"))

        conflict = library(funcs=((0xAAAAAAAA, 0x10100),
                                  (0xBBBBBBBB, 0x10100)))
        cases.append((conflict, "entry 0x10100 already bound"))

        bad_nid = library(funcs=((0x1_0000_0000, 0x10100),))
        cases.append((bad_nid, "NID 0x100000000 outside 32 bits"))

        zero_entry = library(funcs=((0xAAAAAAAA, 0),))
        cases.append((zero_entry, "entry address is null"))

        for imports, needle in cases:
            with self.subTest(needle=needle):
                result = service_stubs.generate_service_stubs([imports])
                self.assertIsNone(result["source"])
                self.assertTrue(any(needle in error
                                    for error in result["errors"]),
                                result["errors"])


if __name__ == "__main__":
    unittest.main()
