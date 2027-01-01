#!/usr/bin/env python3
"""Extract embedded SPU images from a PPU executable and lift them.

Documented evidence only: an SPU image is an ELF32 big-endian
executable with e_machine EM_SPU (23) and e_type ET_EXEC or
ET_DYN (SPU ABI), embedded in the PPU binary's load segments.
Candidates are ELFCLASS32 headers inside PT_LOAD segments or
SHT_PROGBITS sections of the outer ELF64 PowerPC executable;
the outer header itself is ELFCLASS64 and never a candidate.
Every candidate is validated whole: header shape, program and
section ranges inside the containing range, segment memory
inside the local store, no overlapping load segments, and an
entry point inside an executable segment. A truncated,
oversized or unsupported candidate is a named error and no
image is returned at all, never a partial extraction and never
a guess. Written from scratch; see docs/LAYOUT.md for the
reference decision.
"""
import argparse
import os
import struct
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "elf"))
import analyze_elf  # noqa: E402
from spu_lift import lift_block  # noqa: E402

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFDATA2MSB = 2
EM_SPU = 23
ET_NAMES = {0: "ET_NONE", 1: "ET_REL", 2: "ET_EXEC", 3: "ET_DYN",
            4: "ET_CORE"}
EHDR_SIZE = 52
PHDR_SIZE = 32
SHDR_SIZE = 40
PT_LOAD = 1
SHT_NOBITS = 8
LOCAL_STORE_SIZE = 256 * 1024


@dataclass
class SpuSegment:
    offset: int
    vaddr: int
    filesz: int
    memsz: int
    flags: int


@dataclass
class SpuImage:
    offset: int          # file offset inside the outer executable
    size: int            # carved image size in bytes
    entry: int           # local-store entry address
    segments: list       # list[SpuSegment], PT_LOAD only
    sources: tuple       # outer ranges that contain the whole image
    data: bytes          # the carved image bytes


@dataclass
class ExtractionResult:
    images: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def _outer_ranges(report, total):
    """File ranges of the outer executable that may embed an image."""
    ranges = []
    for segment in report["program_headers"]:
        if segment["type"] != "PT_LOAD" or not segment["filesz"]:
            continue
        start = segment["offset"]
        end = min(start + segment["filesz"], total)
        if start < end:
            ranges.append((start, end, f"segment {segment['index']}"))
    for section in report["sections"]:
        if section["type_id"] != 1 or not section["size"]:
            continue
        start = section["offset"]
        end = min(start + section["size"], total)
        if start < end:
            name = section["name"] or str(section["index"])
            ranges.append((start, end, f"section {name}"))
    return ranges


def _validate(data, offset, ranges, local_store_size):
    """Validate one candidate; return (SpuImage or None, errors)."""
    errors = []
    at = f"SPU image candidate at {offset:#x}"
    if offset + EHDR_SIZE > len(data):
        return None, [f"truncated {at}: header needs {EHDR_SIZE} "
                      f"bytes, {len(data) - offset} remain"]
    ident = data[offset:offset + 16]
    if ident[5] != ELFDATA2MSB:
        errors.append(f"unsupported {at}: data encoding {ident[5]}, "
                      f"expected big-endian ({ELFDATA2MSB})")
    e_type, e_machine, e_version, entry, phoff, shoff, _flags, \
        ehsize, phentsize, phnum, shentsize, shnum, _shstrndx = \
        struct.unpack_from(">HHIIIIIHHHHHH", data, offset + 16)
    if e_machine != EM_SPU:
        errors.append(f"unsupported {at}: e_machine {e_machine}, "
                      f"expected EM_SPU ({EM_SPU})")
    if e_type not in (2, 3):
        errors.append(f"unsupported {at}: e_type "
                      f"{ET_NAMES.get(e_type, e_type)}, expected "
                      f"ET_EXEC or ET_DYN")
    if ident[6] != 1 or e_version != 1:
        errors.append(f"unsupported {at}: ELF version "
                      f"{ident[6]}/{e_version}, expected 1")
    if ehsize != EHDR_SIZE:
        errors.append(f"unsupported {at}: e_ehsize {ehsize}, "
                      f"expected {EHDR_SIZE}")
    if phnum and phentsize != PHDR_SIZE:
        errors.append(f"unsupported {at}: e_phentsize {phentsize}, "
                      f"expected {PHDR_SIZE}")
    if shnum and shentsize != SHDR_SIZE:
        errors.append(f"unsupported {at}: e_shentsize {shentsize}, "
                      f"expected {SHDR_SIZE}")
    if errors:
        return None, errors

    extent = EHDR_SIZE
    if phnum:
        extent = max(extent, phoff + phnum * phentsize)
    if shoff and shnum:
        extent = max(extent, shoff + shnum * shentsize)
    segments = []
    for i in range(phnum):
        at_phdr = offset + phoff + i * phentsize
        if at_phdr + PHDR_SIZE > len(data):
            errors.append(f"truncated {at}: program header {i} "
                          f"outside file")
            break
        p_type, p_offset, p_vaddr, _paddr, p_filesz, p_memsz, \
            p_flags, p_align = struct.unpack_from(
                ">IIIIIIII", data, at_phdr)
        extent = max(extent, p_offset + p_filesz)
        if p_type != PT_LOAD:
            continue
        if p_filesz > p_memsz:
            errors.append(f"unsupported {at}: segment {i} filesz "
                          f"{p_filesz} exceeds memsz {p_memsz}")
        if p_align > 1 and (p_align & (p_align - 1)
                            or p_vaddr % p_align != p_offset % p_align):
            errors.append(f"unsupported {at}: segment {i} align "
                          f"{p_align} breaks address congruence")
        if p_vaddr + p_memsz > local_store_size:
            errors.append(f"{at}: segment {i} memory "
                          f"{p_vaddr:#x}+{p_memsz} exceeds local "
                          f"store of {local_store_size} bytes")
        segments.append(SpuSegment(p_offset, p_vaddr, p_filesz,
                                   p_memsz, p_flags))
    if shoff and shnum and not errors:
        for i in range(shnum):
            at_shdr = offset + shoff + i * shentsize
            if at_shdr + SHDR_SIZE > len(data):
                errors.append(f"truncated {at}: section header {i} "
                              f"outside file")
                break
            # Elf32 section header: name, type, flags, addr,
            # offset, size, link, info, align, entsize (10 words).
            fields = struct.unpack_from(">IIIIIIIIII", data, at_shdr)
            s_type, s_offset, s_size = fields[1], fields[4], fields[5]
            if s_type != SHT_NOBITS:
                extent = max(extent, s_offset + s_size)
    if not segments and not errors:
        errors.append(f"unsupported {at}: no PT_LOAD segments")
    ordered = sorted((s for s in segments if s.memsz),
                     key=lambda s: s.vaddr)
    for prev, cur in zip(ordered, ordered[1:]):
        if cur.vaddr < prev.vaddr + prev.memsz:
            errors.append(f"unsupported {at}: load segments overlap "
                          f"in local store at {cur.vaddr:#x}")
    if entry % 4 or not any(
            s.flags & 1 and s.vaddr <= entry < s.vaddr + s.filesz
            for s in segments):
        errors.append(f"unsupported {at}: entry {entry:#x} is not "
                      f"inside an executable load segment")
    sources = tuple(name for start, end, name in ranges
                    if start <= offset and offset + extent <= end)
    if not sources:
        errors.append(f"truncated {at}: image extent {extent} bytes "
                      f"runs past its containing segment or section")
    if errors:
        return None, errors
    return SpuImage(offset=offset, size=extent, entry=entry,
                    segments=segments, sources=sources,
                    data=data[offset:offset + extent]), []


def extract_spu_images(data, local_store_size=LOCAL_STORE_SIZE):
    """Extract every embedded SPU image from PPU executable bytes.

    Atomic: if any candidate is truncated, oversized or an
    unsupported shape, errors name each one and no images are
    returned. No candidate at all is an empty result, not an error.
    """
    report = analyze_elf.analyze(data)
    if report["kind"] != "elf64-ppc64-be":
        return ExtractionResult(errors=[
            f"unsupported outer executable: kind {report['kind']}, "
            f"expected ELF64 PowerPC big-endian"])
    if report["errors"]:
        return ExtractionResult(errors=[
            f"outer executable: {error}" for error in report["errors"]])
    ranges = _outer_ranges(report, len(data))
    candidates = set()
    for start, end, _name in ranges:
        at = start
        while True:
            at = data.find(ELF_MAGIC, at, end)
            if at < 0:
                break
            if at + 5 <= len(data) and data[at + 4] == ELFCLASS32:
                candidates.add(at)
            at += 4
    images = []
    errors = []
    for offset in sorted(candidates):
        image, found = _validate(data, offset, ranges,
                                 local_store_size)
        errors.extend(found)
        if image is not None:
            images.append(image)
    if errors:
        return ExtractionResult(errors=errors)
    return ExtractionResult(images=images)


def local_store_image(image, size=LOCAL_STORE_SIZE):
    """The image loaded into a local store of the given size.

    Segment file bytes land at their local-store addresses; the
    memsz tail and everything else is zero.
    """
    store = bytearray(size)
    for segment in image.segments:
        if segment.vaddr + segment.memsz > size:
            raise ValueError(
                f"segment at {segment.vaddr:#x}+{segment.memsz} "
                f"exceeds local store of {size} bytes")
        store[segment.vaddr:segment.vaddr + segment.filesz] = \
            image.data[segment.offset:segment.offset + segment.filesz]
    return bytes(store)


def lift_image(image, function_name):
    """Lift the image's executable segment from its entry point."""
    for segment in image.segments:
        if segment.flags & 1 and \
                segment.vaddr <= image.entry < \
                segment.vaddr + segment.filesz:
            start = segment.offset + (image.entry - segment.vaddr)
            code = image.data[start:segment.offset + segment.filesz]
            if len(code) % 4:
                raise ValueError(
                    f"executable segment at {segment.vaddr:#x} has "
                    f"{len(code)} bytes from entry, not a multiple "
                    f"of 4")
            words = struct.unpack(f">{len(code) // 4}I", code)
            return lift_block(list(words), image.entry, function_name)
    raise ValueError(
        f"entry {image.entry:#x} is not inside an executable "
        f"load segment")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="decrypted PPU executable")
    args = parser.parse_args(argv)
    try:
        with open(args.path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        print(f"unreadable: {args.path}: {exc.strerror}",
              file=sys.stderr)
        return 2
    result = extract_spu_images(data)
    for image in result.images:
        print(f"spu image: offset={image.offset:#x} "
              f"size={image.size} entry={image.entry:#x} "
              f"sources={','.join(image.sources)}")
    for error in result.errors:
        print(f"error: {error}")
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
