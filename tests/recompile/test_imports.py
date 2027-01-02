"""Synthetic import dispatch: pc at an import entry calls its stub.

A direct call, or any arrival of pc at a bound import entry, goes
through the dispatcher to the named service stub: a registered
service passes through, a missing or unknown-library service is
refused by library and NID and execution resumes. The full pipeline
reads the import table from a synthetic ELF, rebases the entry to
the load base, and runs to execution. No game data.
"""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "recompile"))

import pipeline  # noqa: E402
import service_stubs  # noqa: E402
from ppu_dispatch import lift_program  # noqa: E402

BASE = 0x10000
IMPORT_ENTRY = 0x20000

# main: save lr; call the import entry; r3 += 1; restore lr; return
WORDS = [
    0x7CC802A6,  # mflr r6
    0x48000001 | ((IMPORT_ENTRY - (BASE + 4)) & 0x03FFFFFC),  # bl entry
    0x38630001,  # addi r3, r3, 1
    0x7CC803A6,  # mtlr r6
    0x4E800020,  # blr
]


def library(name="cellSynthetic", nid=0xAAAAAAAA, entry=IMPORT_ENTRY):
    return {
        "library": name, "version": 1, "attribute": 0,
        "num_func": 1, "num_var": 0, "num_tls": 0,
        "func_nids": [nid], "func_entries": [entry],
        "var_nids": [], "var_entries": [],
        "tls_nids": [], "tls_entries": [],
    }


def run_generated(source, image, entry, body="", lr=0):
    image_list = ", ".join(f"0x{byte:02x}" for byte in image)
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

namespace lbp3::guest {{ void dispatch(PpuState&, GuestMemory&, Kernel&,
                                       std::uint64_t); }}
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
    lbp3::GuestMemory memory({BASE + len(image)});
    const std::uint8_t image[] = {{{image_list}}};
    std::uint8_t* p = memory.data({BASE});
    for (std::size_t i = 0; i < sizeof(image); ++i) p[i] = image[i];
    lbp3::PpuState s;
    s.pc = 0x{entry:x};
    s.lr = 0x{lr:x};
{body}
    lbp3::guest::dispatch(s, memory, kernel, 100000);
    std::printf("r3=%lld pc=%llu trapped=%d trap_reason=%s "
                "refusals=%llu\\n",
                static_cast<long long>(
                    static_cast<std::int64_t>(s.gpr[3])),
                static_cast<unsigned long long>(s.pc),
                s.trapped ? 1 : 0, s.trap_reason,
                static_cast<unsigned long long>(
                    counters.service_refusals));
    for (const std::string& line : log.lines()) {{
        std::printf("log=%s\\n", line.c_str());
    }}
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        gen = os.path.join(tmp, "program.cpp")
        main_path = os.path.join(tmp, "main.cpp")
        exe = os.path.join(tmp, "run")
        with open(gen, "w") as f:
            f.write(source)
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
             os.path.join(engine, "services", "boot_services.cpp"),
             "-o", exe], check=True, capture_output=True, text=True)
        return subprocess.run([exe], check=True, capture_output=True,
                              text=True).stdout


def dispatch_source(imports):
    stubs = service_stubs.generate_service_stubs(imports)
    assert stubs["errors"] == [], stubs["errors"]
    return lift_program(WORDS, BASE, [BASE], imports=stubs)


def words_image(words=WORDS):
    return b"".join(struct.pack(">I", word) for word in words)


class ImportDispatchTests(unittest.TestCase):
    def test_implemented_service_passes_through_dispatcher(self):
        source = dispatch_source([library()])
        out = run_generated(source, words_image(), BASE, body="""
    kernel.register_service("cellSynthetic:0xaaaaaaaa",
                            [] { return 41; });
""")
        # 41 from the service, +1 after the call resumes.
        self.assertIn("r3=42 pc=0 trapped=0", out)
        self.assertIn("refusals=0", out)

    def test_missing_service_refused_named_and_resumes(self):
        source = dispatch_source([library()])
        out = run_generated(source, words_image(), BASE)
        # -1 from the refusal, +1 after the call resumes; no trap.
        self.assertIn("r3=0 pc=0 trapped=0", out)
        self.assertIn("refusals=1", out)
        self.assertIn(
            'event=service_refused detail="cellSynthetic:0xaaaaaaaa '
            'reason=not_implemented"', out)

    def test_unknown_library_refused_by_name(self):
        source = dispatch_source(
            [library(name="cellUnknown", nid=0x12345678)])
        out = run_generated(source, words_image(), BASE)
        self.assertIn("r3=0 pc=0 trapped=0", out)
        self.assertIn("refusals=1", out)
        self.assertIn(
            'event=service_refused detail="cellUnknown:0x12345678 '
            'reason=not_implemented"', out)

    def test_pc_arriving_at_import_entry_calls_stub(self):
        # No direct call: pc starts on the import entry with lr at
        # the resume instruction, as an indirect branch would leave it.
        source = dispatch_source([library()])
        out = run_generated(source, words_image(), IMPORT_ENTRY,
                            lr=BASE + 8)
        self.assertIn("r3=0 pc=0 trapped=0", out)
        self.assertIn("refusals=1", out)


def build_elf(import_entry=0x80):
    """ELF whose code calls a PRX import stub slot at vaddr 0x80."""
    data = bytearray(0x2000)
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 2
    data[6] = 1
    struct.pack_into(">HHIQQQIHHHHHH", data, 16,
                     2, 21, 1, 0, 64, 0, 0, 64, 56, 2, 64, 0, 0)
    # PT_LOAD: vaddr 0 at file offset 0x1000, 0x400 bytes.
    struct.pack_into(">IIQQQQQQ", data, 64,
                     1, 5, 0x1000, 0, 0, 0x400, 0x400, 0x1000)
    # Proc PRX param: no exports, libstub range 0x200..0x22c.
    struct.pack_into(">IIQQQQQQ", data, 64 + 56,
                     0x60000002, 4, 0x500, 0x500, 0x500, 0x20, 0x20, 4)
    struct.pack_into(">IIIIIIII", data, 0x500,
                     0x20, 0x1B434CEC, 1, 0, 0, 0, 0x200, 0x22C)
    words = [
        0x7CC802A6,  # mflr r6
        0x48000001 | ((import_entry - 4) & 0x03FFFFFC),  # bl stub slot
        0x38630001,  # addi r3, r3, 1
        0x7CC803A6,  # mtlr r6
        0x4E800020,  # blr
    ]
    for i in range(0x100):
        struct.pack_into(">I", data, 0x1000 + 4 * i, 0x60000000)
    for i, word in enumerate(words):
        struct.pack_into(">I", data, 0x1000 + 4 * i, word)
    # Libstub entry at vaddr 0x200: one function import.
    data[0x1200] = 0x2C
    struct.pack_into(">HHHHH", data, 0x1202, 1, 0, 1, 0, 0)
    struct.pack_into(">IIIIIII", data, 0x1210,
                     0x240, 0x260, 0x280, 0, 0, 0, 0)
    data[0x1240:0x1240 + 14] = b"cellSynthetic\x00"
    struct.pack_into(">I", data, 0x1260, 0xAAAAAAAA)
    struct.pack_into(">I", data, 0x1280, import_entry)
    return bytes(data)


class ImportPipelineTests(unittest.TestCase):
    def test_elf_with_import_runs_to_execution(self):
        result = pipeline.run_pipeline(build_elf(), capacity=0x1000,
                                       base=BASE)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["stage"], "done")
        self.assertTrue(result["dispatch_needs_kernel"])
        self.assertEqual(
            [(b["library"], b["nid"], b["entry"])
             for b in result["imports"]],
            [("cellSynthetic", 0xAAAAAAAA, BASE + 0x80)])

        out = run_generated(result["source"], result["image"],
                            result["entry"], body="""
    kernel.register_service("cellSynthetic:0xaaaaaaaa",
                            [] { return 41; });
""")
        self.assertIn("r3=42 pc=0 trapped=0", out)
        self.assertIn("refusals=0", out)

        out = run_generated(result["source"], result["image"],
                            result["entry"])
        self.assertIn("r3=0 pc=0 trapped=0", out)
        self.assertIn("refusals=1", out)
        self.assertIn("cellSynthetic:0xaaaaaaaa", out)

    def test_import_entry_outside_segments_stops_at_imports(self):
        result = pipeline.run_pipeline(build_elf(import_entry=0x9000),
                                       capacity=0x1000, base=BASE)
        self.assertEqual(result["stage"], "imports")
        self.assertIsNone(result["source"])
        self.assertTrue(any("0x9000" in e for e in result["errors"]))

    def test_import_entry_overlapping_code_named(self):
        # Entry points into the middle of main's reachable code.
        result = pipeline.run_pipeline(build_elf(import_entry=0x8),
                                       capacity=0x1000, base=BASE)
        self.assertEqual(result["stage"], "discover")
        self.assertIsNone(result["source"])
        self.assertTrue(any("import" in e for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
