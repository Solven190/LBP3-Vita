"""End-to-end recompilation pipeline: ELF bytes to lifted C++.

Stages, in order, each feeding the next and none skipping a
failure: load (analyze, place segments in a bounded image, apply
SCE relocations), imports (PRX import tables become named service
stubs, entries rebased to the load base), discover (function
boundaries from the entry point, evidence only, import entries
external), lift (generated C++ chunks plus the pc dispatcher,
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
from ppu_functions import DiscoveryError, discover_functions  # noqa: E402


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


def run_pipeline(data, capacity, base=None):
    """Return a result dict; source is C++ text only on success."""
    result = {"stage": "load", "errors": [], "base": base,
              "entry": None, "toc": None, "entry_descriptor": False,
              "applied": 0, "image": None,
              "functions": [], "chunks": [], "source": None,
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
    try:
        program = discover_functions(
            words, loaded["base"], [result["entry"]],
            external_entries=[b["entry"]
                              for b in result["imports"]])
    except DiscoveryError as error:
        result["errors"] = [str(error)]
        return result
    result["functions"] = [(f.start, f.end) for f in program.functions]
    result["chunks"] = list(program.chunks)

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
        else:
            positional.append(arg)
            index += 1
    if len(positional) != 2 or capacity is None:
        print("usage: pipeline.py INPUT.elf OUTPUT.cpp "
              "--capacity BYTES [--base ADDRESS]", file=sys.stderr)
        return 2
    with open(positional[0], "rb") as f:
        data = f.read()
    result = run_pipeline(data, capacity, base=base)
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
