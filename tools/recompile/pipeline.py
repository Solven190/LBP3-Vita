"""End-to-end recompilation pipeline: ELF bytes to lifted C++.

Stages, in order, each feeding the next and none skipping a
failure: load (analyze, place segments in a bounded image, apply
SCE relocations), imports (PRX import tables become named service
stubs, entries rebased to the load base), discover (function
boundaries from the entry point and from function descriptors
scanned in data segments, evidence only, import entries
external; a descriptor seed that cannot be discovered cleanly
is refused by name in the result, not fatal, and a soft
function's direct callee is seeded soft itself under the same
refusal rule. By default the whole soft-callee closure is
seeded in one cycle: every seed still rests on descriptor plus
direct-call evidence (never a bare pointer), each address is
seeded soft at most once so the closure terminates, and a
per-descriptor bound only forced one generate/build cycle per
observed address, because the callees execution reaches first
are typically named by a single soft caller and rank last.
An explicit soft_callee_limit still bounds the closure, spent
on the callees the most distinct soft callers name (address
only breaking ties), with callees past the bound refused by
name in the result; execution-profile seeds --
addresses a prior run demonstrably reached, supplied as input
data, never hardcoded -- are seeded proven-reachable instead,
override soft refusal or the limit, and hard-fail discovery
if undiscoverable; profile seeding is monotonic under the
limit, profile-proven functions and their direct-callee
closure exempt from (additive to) it and the budget counting
only soft-only admissions, so adding profile seeds never
removes a previously admitted soft function), lift
(generated C++ chunks plus the pc dispatcher,
which routes pc at an import entry to its stub). A failure stops
the pipeline at its stage, named by
stage and reason, with no generated source; unknown relocations,
instructions and targets are named by the stage that meets them,
never guessed.

The result carries the loaded image beside the generated source,
so a caller can map the image into guest memory at the load base
and run the dispatcher against it.
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "elf"))
import analyze_elf  # noqa: E402
import load_image  # noqa: E402
import service_stubs  # noqa: E402
from ppu_dispatch import lift_program  # noqa: E402
from ppu_functions import (DiscoveryError, discover_functions,  # noqa: E402
                           scan_data_descriptors)


def _rebase_imports(imports, segments):
    """Rebase PRX import entries from vaddr to load addresses.

    An entry outside every loaded segment cannot be placed, so it
    is a named error rather than a guess.
    """
    errors = []
    rebased = []
    for item in imports:
        copy = dict(item)
        for key in ("func_entries", "var_entries", "tls_entries"):
            entries = []
            for entry in item.get(key) or []:
                placed = None
                for segment in segments:
                    start = segment["vaddr"]
                    if start <= entry < start + segment["memsz"]:
                        placed = segment["load_addr"] + entry - start
                        break
                if placed is None:
                    errors.append(
                        f"{item.get('library')} import entry "
                        f"{entry:#x} is outside every loaded segment")
                else:
                    entries.append(placed)
            copy[key] = entries
        rebased.append(copy)
    return rebased, errors


def read_profile_seeds(path):
    """Read execution-profile seed addresses from a text file.

    One address per line (hex with 0x or decimal), blank lines
    and #-comments ignored. The file is input data from a prior
    run; no address is ever baked into the pipeline itself.
    """
    seeds = []
    with open(path) as f:
        for line in f:
            text = line.split("#", 1)[0].strip()
            if text:
                seeds.append(int(text, 0))
    return seeds


def run_pipeline(data, capacity, base=None, soft_callee_limit=None,
                 profile_seeds=()):
    """Return a result dict; source is C++ text only on success."""
    result = {"stage": "load", "errors": [], "base": base,
              "entry": None, "toc": None, "entry_descriptor": False,
              "malloc_pagesize": None, "primary_stacksize": None,
              "applied": 0, "image": None,
              "functions": [], "chunks": [], "source": None,
              "data_seeds": 0, "refused_data_seeds": [],
              "soft_callee_seeds": 0, "profile_seeds": 0,
              "imports": [], "unsupported_imports": [],
              "dispatch_needs_kernel": False}

    loaded = load_image.load_image(data, capacity, base=base)
    if loaded["errors"]:
        result["errors"] = loaded["errors"]
        return result
    if loaded["entry"] is None:
        result["errors"] = [
            "entry point is outside the loaded image "
            f"{loaded['base']:#x}.."
            f"{loaded['base'] + len(loaded['image']):#x}"]
        return result
    result["base"] = loaded["base"]
    result["entry"] = loaded["entry"]
    # PPC64 ELFv1 entry may point at a function descriptor (OPD)
    # in data: {code, toc, env}. Resolve it generally: entry in a
    # non-executable segment whose first qword lands in an
    # executable segment and whose TOC lands in the image. The
    # caller loads toc into r2 before dispatch.
    segments = loaded["segments"]
    def segment_of(addr):
        for segment in segments:
            start = segment["load_addr"]
            if start <= addr < start + segment["memsz"]:
                return segment
        return None
    def rebase(vaddr):
        for segment in segments:
            start = segment["vaddr"]
            if start <= vaddr < start + segment["memsz"]:
                return segment["load_addr"] + vaddr - start
        return None
    entry_segment = segment_of(loaded["entry"])
    if entry_segment is not None and "x" not in entry_segment["flags"]:
        offset = loaded["entry"] - loaded["base"]
        image = loaded["image"]
        if offset + 12 > len(image):
            result["errors"] = [
                f"entry descriptor at {loaded['entry']:#x} runs "
                "past the loaded image"]
            return result
        # PS3 descriptors hold 32-bit code/toc/env words.
        code_vaddr, toc_vaddr = struct.unpack_from(">II", image, offset)
        code = rebase(code_vaddr)
        toc = rebase(toc_vaddr)
        code_segment = segment_of(code) if code is not None else None
        if code is None or code_segment is None \
                or "x" not in code_segment["flags"] or toc is None:
            result["errors"] = [
                f"entry descriptor at {loaded['entry']:#x} does not "
                f"name executable code and a TOC in the image "
                f"(code={code_vaddr:#x} toc={toc_vaddr:#x})"]
            return result
        result["entry"] = code
        result["toc"] = toc
        result["entry_descriptor"] = True
    result["malloc_pagesize"] = loaded["malloc_pagesize"]
    result["primary_stacksize"] = loaded["primary_stacksize"]
    result["applied"] = loaded["applied"]
    result["image"] = loaded["image"]

    result["stage"] = "imports"
    stubs = None
    report = analyze_elf.analyze(data)
    prx = report.get("prx") or {}
    raw_imports = prx.get("imports") or []
    if raw_imports:
        rebased, errors = _rebase_imports(raw_imports,
                                          loaded["segments"])
        if errors:
            result["errors"] = errors
            return result
        stubs = service_stubs.generate_service_stubs(rebased)
        if stubs["errors"]:
            result["errors"] = stubs["errors"]
            return result
        result["imports"] = stubs["bindings"]
        result["unsupported_imports"] = stubs["unsupported"]
        result["dispatch_needs_kernel"] = True

    result["stage"] = "discover"
    image = loaded["image"]
    padded = image + bytes(-len(image) % 4)
    words = list(struct.unpack(f">{len(padded) // 4}I", padded))
    # Indirect call targets are named only by their descriptors
    # in data. Scan the initialized part of every non-executable
    # segment for descriptor pairs whose code lands in an
    # executable segment and whose TOC matches the known TOC;
    # stored words may name vaddrs or load addresses.
    exec_ranges = [(s["load_addr"], s["load_addr"] + s["filesz"])
                   for s in segments if "x" in s["flags"]]
    data_ranges = [(s["load_addr"], s["load_addr"] + s["filesz"])
                   for s in segments if "x" not in s["flags"]]
    data_seeds = scan_data_descriptors(
        words, loaded["base"], exec_ranges, data_ranges,
        toc=result["toc"], rebase=rebase)
    result["data_seeds"] = len(data_seeds)
    # soft_callee_limit=None seeds the whole soft-callee
    # closure, as in discover_functions: descriptor plus
    # direct-call evidence only, each address seeded soft at
    # most once. An explicit limit bounds it instead, with
    # callees past the bound refused by name.
    try:
        program = discover_functions(
            words, loaded["base"], [result["entry"]],
            external_entries=[b["entry"]
                              for b in result["imports"]],
            data_seeds=data_seeds,
            soft_callee_limit=soft_callee_limit,
            profile_seeds=profile_seeds,
            toc=result["toc"])
    except DiscoveryError as error:
        result["errors"] = [str(error)]
        return result
    result["functions"] = [(f.start, f.end) for f in program.functions]
    result["chunks"] = list(program.chunks)
    result["refused_data_seeds"] = list(program.refused_data_seeds)
    result["soft_callee_seeds"] = len(program.soft_callee_seeds)
    result["profile_seeds"] = len(program.profile_seeds)

    result["stage"] = "lift"
    try:
        result["source"] = lift_program(words, loaded["base"],
                                        [result["entry"]],
                                        program=program,
                                        imports=stubs)
    except (DiscoveryError, ValueError) as error:
        result["errors"] = [str(error)]
        result["source"] = None
        return result

    result["stage"] = "done"
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    capacity = None
    base = None
    profile_seeds = []
    positional = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("--capacity", "--base") and index + 1 < len(argv):
            value = int(argv[index + 1], 0)
            if arg == "--capacity":
                capacity = value
            else:
                base = value
            index += 2
        elif arg == "--profile-seeds" and index + 1 < len(argv):
            profile_seeds = read_profile_seeds(argv[index + 1])
            index += 2
        else:
            positional.append(arg)
            index += 1
    if len(positional) != 2 or capacity is None:
        print("usage: pipeline.py INPUT.elf OUTPUT.cpp "
              "--capacity BYTES [--base ADDRESS] "
              "[--profile-seeds FILE]", file=sys.stderr)
        return 2
    with open(positional[0], "rb") as f:
        data = f.read()
    result = run_pipeline(data, capacity, base=base,
                          profile_seeds=profile_seeds)
    if result["errors"]:
        for error in result["errors"]:
            print(f"stage={result['stage']} error: {error}",
                  file=sys.stderr)
        return 1
    with open(positional[1], "w") as f:
        f.write(result["source"])
    toc = f" toc={result['toc']:#x}" if result["toc"] is not None else ""
    print(f"entry={result['entry']:#x}{toc} base={result['base']:#x} "
          f"relocations={result['applied']} "
          f"functions={len(result['functions'])} "
          f"chunks={len(result['chunks'])} "
          f"imports={len(result['imports'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
