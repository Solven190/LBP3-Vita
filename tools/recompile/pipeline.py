"""End-to-end recompilation pipeline: ELF bytes to lifted C++.

Stages, in order, each feeding the next and none skipping a
failure: load (analyze, place segments in a bounded image, apply
SCE relocations), discover (function boundaries from the entry
point, evidence only), lift (generated C++ chunks plus the pc
dispatcher). A failure stops the pipeline at its stage, named by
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
import load_image  # noqa: E402
from ppu_dispatch import lift_program  # noqa: E402
from ppu_functions import DiscoveryError, discover_functions  # noqa: E402


def run_pipeline(data, capacity, base=None):
    """Return a result dict; source is C++ text only on success."""
    result = {"stage": "load", "errors": [], "base": base,
              "entry": None, "applied": 0, "image": None,
              "functions": [], "chunks": [], "source": None}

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
    result["applied"] = loaded["applied"]
    result["image"] = loaded["image"]

    result["stage"] = "discover"
    image = loaded["image"]
    padded = image + bytes(-len(image) % 4)
    words = list(struct.unpack(f">{len(padded) // 4}I", padded))
    try:
        program = discover_functions(words, loaded["base"],
                                     [loaded["entry"]])
    except DiscoveryError as error:
        result["errors"] = [str(error)]
        return result
    result["functions"] = [(f.start, f.end) for f in program.functions]
    result["chunks"] = list(program.chunks)

    result["stage"] = "lift"
    try:
        result["source"] = lift_program(words, loaded["base"],
                                        [loaded["entry"]],
                                        program=program)
    except DiscoveryError as error:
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
    print(f"entry={result['entry']:#x} base={result['base']:#x} "
          f"relocations={result['applied']} "
          f"functions={len(result['functions'])} "
          f"chunks={len(result['chunks'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
