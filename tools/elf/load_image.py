"""Load ELF segments into a bounded guest image and apply relocations.

Segment loading follows the standard ELF program header rules: file
bytes are copied, the memsz tail past filesz is zero-filled, and the
whole span must fit the caller's capacity. SCE PPU relocations follow
the public PS3 PRX documentation: the patched address is the patched
segment's load base plus r_offset, and the applied value is the symbol
segment's load base plus r_addend. Patch formulas are the documented
PowerPC64 ELF ones for the supported types.

Atomic: every segment and relocation is validated before anything is
written, and any error returns no image at all rather than a partial
one. Unknown or unsupported relocation types, targets outside the
image and patches outside their segment are named errors, never
guessed. Standard RELA entries need symbol resolution and are refused
by name; TOC-relative types need a TOC base this loader is not given.
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_elf

PT_LOAD = 1

# type id -> (field size, alignment)
_FIELD = {
    0: (0, 1),    # R_PPC64_NONE
    1: (4, 4),    # R_PPC64_ADDR32
    4: (2, 2),    # R_PPC64_ADDR16_LO
    5: (2, 2),    # R_PPC64_ADDR16_HI
    6: (2, 2),    # R_PPC64_ADDR16_HA
    10: (4, 4),   # R_PPC64_REL24
    11: (4, 4),   # R_PPC64_REL14
}


def _patch_bytes(reloc, image, image_offset, patch_addr, value, errors):
    """Return the bytes to write, or None with a named error."""
    r_type = reloc["type_id"]
    if r_type == 0:
        return b""
    if r_type == 1:
        if not 0 <= value <= 0xFFFFFFFF:
            errors.append(
                f"relocation at {patch_addr:#x} value {value:#x} "
                "does not fit R_PPC64_ADDR32")
            return None
        return struct.pack(">I", value)
    if r_type == 4:
        return struct.pack(">H", value & 0xFFFF)
    if r_type == 5:
        return struct.pack(">H", (value >> 16) & 0xFFFF)
    if r_type == 6:
        return struct.pack(">H", ((value + 0x8000) >> 16) & 0xFFFF)
    if r_type in (10, 11):
        mask = 0x03FFFFFC if r_type == 10 else 0x0000FFFC
        limit = 1 << 25 if r_type == 10 else 1 << 15
        displacement = value - patch_addr
        if displacement % 4 or not -limit <= displacement < limit:
            errors.append(
                f"relocation at {patch_addr:#x} displacement "
                f"{displacement} does not fit {reloc['type']}")
            return None
        word = struct.unpack_from(">I", image, image_offset)[0]
        return struct.pack(">I", (word & ~mask) | (displacement & mask))
    errors.append(
        f"relocation at {patch_addr:#x} type {reloc['type']} "
        f"({r_type}) unsupported")
    return None


def load_image(data, capacity, base=None):
    """Return a result dict; image is bytes on success, None on error."""
    result = {"image": None, "base": base, "entry": None,
              "segments": [], "applied": 0, "errors": []}
    errors = result["errors"]
    if not isinstance(capacity, int) or capacity <= 0:
        errors.append(f"capacity {capacity!r} is not a positive size")
        return result
    report = analyze_elf.analyze(data)
    if report["errors"]:
        errors.extend(report["errors"])
        return result

    loads = [s for s in report["program_headers"]
             if s["type_id"] == PT_LOAD and s["memsz"]]
    if not loads:
        errors.append("no PT_LOAD segment with memory size to load")
        return result
    origin = min(s["vaddr"] for s in loads)
    span = max(s["vaddr"] + s["memsz"] for s in loads) - origin
    if span > capacity:
        errors.append(
            f"image needs {span} bytes, capacity is {capacity}")
        return result
    if base is None:
        base = origin
    result["base"] = base

    ordered = sorted(loads, key=lambda s: s["vaddr"])
    for previous, current in zip(ordered, ordered[1:]):
        if current["vaddr"] < previous["vaddr"] + previous["memsz"]:
            errors.append(
                f"PT_LOAD segments {previous['index']} and "
                f"{current['index']} overlap in memory")
    for segment in loads:
        align = segment["align"]
        if align > 1:
            if align & (align - 1):
                errors.append(
                    f"segment {segment['index']} alignment {align} "
                    "is not a power of two")
            elif segment["vaddr"] % align != segment["offset"] % align:
                errors.append(
                    f"segment {segment['index']} address and file offset "
                    f"disagree modulo alignment {align}")
    if errors:
        return result

    image = bytearray(span)
    by_index = {}
    for segment in loads:
        image_offset = segment["vaddr"] - origin
        image[image_offset:image_offset + segment["filesz"]] = \
            data[segment["offset"]:segment["offset"] + segment["filesz"]]
        placed = dict(segment)
        placed["load_addr"] = base + image_offset
        placed["image_offset"] = image_offset
        by_index[segment["index"]] = placed
        result["segments"].append(placed)

    patches = []
    written = []
    for reloc in report["relocations"]:
        where = f"{reloc['source']} relocation"
        if reloc["kind"] != "sce_ppu":
            errors.append(
                f"{where} is a standard RELA entry; symbol resolution "
                "is not implemented")
            continue
        if reloc["unknown_flag"]:
            errors.append(
                f"{where} has the undocumented top flag bit set")
            continue
        patched = by_index.get(reloc["patched_segment"])
        symbol = by_index.get(reloc["symbol_segment"])
        if patched is None:
            errors.append(
                f"{where} patched segment {reloc['patched_segment']} "
                "is not a loaded PT_LOAD segment")
            continue
        if symbol is None:
            errors.append(
                f"{where} symbol segment {reloc['symbol_segment']} "
                "is not a loaded PT_LOAD segment")
            continue
        if reloc["type_id"] not in _FIELD:
            errors.append(
                f"{where} type {reloc['type']} ({reloc['type_id']}) "
                "unsupported")
            continue
        size, alignment = _FIELD[reloc["type_id"]]
        offset = reloc["offset"]
        patch_addr = patched["load_addr"] + offset
        if offset < 0 or offset + size > patched["memsz"]:
            errors.append(
                f"{where} patch at segment {patched['index']} offset "
                f"{offset:#x} outside segment {patched['index']} "
                f"memory size {patched['memsz']:#x}")
            continue
        if patch_addr % alignment:
            errors.append(
                f"{where} patch address {patch_addr:#x} is not "
                f"{alignment}-byte aligned")
            continue
        value = symbol["load_addr"] + reloc["addend"]
        if reloc["type_id"] != 0 and not base <= value <= base + span:
            errors.append(
                f"{where} target {value:#x} outside image "
                f"{base:#x}..{base + span:#x}")
            continue
        image_offset = patched["image_offset"] + offset
        for start, end in written:
            if size and image_offset < end and start < image_offset + size:
                errors.append(
                    f"{where} patch at {patch_addr:#x} overlaps an "
                    "earlier patch")
                break
        else:
            patch = _patch_bytes(reloc, image, image_offset, patch_addr,
                                 value, errors)
            if patch is not None:
                patches.append((image_offset, patch))
                if size:
                    written.append((image_offset, image_offset + size))
    if errors:
        return result

    for image_offset, patch in patches:
        image[image_offset:image_offset + len(patch)] = patch
    result["image"] = bytes(image)
    result["applied"] = len(patches)
    entry = report["entry"]
    if entry is not None and origin <= entry < origin + span:
        result["entry"] = base + (entry - origin)
    return result
