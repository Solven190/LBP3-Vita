"""Discover SPU chunks across segments and generate a dispatcher.

Boundaries come from evidence only: the entry point and direct
call targets seed functions, direct branch targets are labels,
and call resume sites dispatch so an indirect return landing on
one resumes correctly, including across executable segments.
Each chunk is lifted to the end of its segment through
spu_lift.py; a branch leaving the chunk sets pc and returns, and
the dispatcher routes it to the next chunk. An address with no
chunk traps by name (unknown_pc), as does the step limit. A
direct target outside every executable segment, an unknown
reachable instruction, code falling off a segment end and
overlapping segments are named errors. Unreachable words are
data and are never decoded. Written from scratch; see
docs/LAYOUT.md for the reference decision.
"""
import struct
from dataclasses import dataclass

from spu_decode import UnknownInstruction, decode
from spu_lift import lift_block


class DiscoveryError(Exception):
    def __init__(self, address, reason):
        self.address = address
        self.reason = reason
        super().__init__(f"discovery at 0x{address:08x}: {reason}")


@dataclass(frozen=True)
class SpuProgram:
    segments: tuple   # ((vaddr, words), ...) executable, sorted
    seeds: tuple
    chunks: tuple
    reachable: frozenset


def _normalise(segments):
    normalised = []
    for vaddr, words in segments:
        words = tuple(words)
        if vaddr % 4:
            raise DiscoveryError(
                vaddr, f"segment address 0x{vaddr:08x} is not "
                       f"4-aligned")
        if not words:
            raise DiscoveryError(
                vaddr, f"segment at 0x{vaddr:08x} has no words")
        normalised.append((vaddr, words))
    normalised.sort()
    for (prev_addr, prev_words), (addr, _words) in zip(
            normalised, normalised[1:]):
        if addr < prev_addr + 4 * len(prev_words):
            raise DiscoveryError(
                addr, f"executable segments overlap at 0x{addr:08x}")
    return tuple(normalised)


def discover_spu(segments, entry):
    """Discover seeds and dispatch chunks from evidence only."""
    segments = _normalise(segments)

    def segment_of(address):
        for vaddr, words in segments:
            if vaddr <= address < vaddr + 4 * len(words):
                return vaddr, words
        return None

    if entry % 4 or segment_of(entry) is None:
        raise DiscoveryError(
            entry, f"entry 0x{entry:08x} is not inside an "
                   f"executable segment")

    seeds = {entry}
    chunks = {entry}
    reachable = set()
    stack = [entry]
    while stack:
        address = stack.pop()
        if address in reachable:
            continue
        found = segment_of(address)
        if found is None:
            raise DiscoveryError(
                address, f"reachable address 0x{address:08x} is "
                         f"outside the image")
        vaddr, words = found
        word = words[(address - vaddr) // 4]
        try:
            instr = decode(word, address)
        except UnknownInstruction:
            raise DiscoveryError(
                address, f"unknown instruction 0x{word:08x} "
                         f"blocks discovery")
        reachable.add(address)
        fallthrough = address + 4
        segment_end = vaddr + 4 * len(words)

        def push_fallthrough():
            if fallthrough < segment_end:
                stack.append(fallthrough)
            elif segment_of(fallthrough) is not None:
                # Execution continues into the next segment; the
                # boundary is evidence for a chunk there.
                chunks.add(fallthrough)
                stack.append(fallthrough)
            else:
                raise DiscoveryError(
                    address, "execution falls off the segment end")

        mnemonic = instr.mnemonic
        if mnemonic in ("br", "bra", "brsl", "brasl"):
            target = instr.ops["target"]
            if target % 4 or segment_of(target) is None:
                raise DiscoveryError(
                    address, f"direct target 0x{target:08x} is "
                             f"outside the image")
            chunks.add(target)
            stack.append(target)
            if mnemonic in ("brsl", "brasl"):
                seeds.add(target)
                chunks.add(fallthrough)
                push_fallthrough()
        elif mnemonic in ("brz", "brnz", "brhz", "brhnz"):
            # Conditional direct branch: the target is a label
            # chunk, never a seed, and the fallthrough stays
            # reachable too. Neither path is guessed.
            target = instr.ops["target"]
            if target % 4 or segment_of(target) is None:
                raise DiscoveryError(
                    address, f"direct target 0x{target:08x} is "
                             f"outside the image")
            chunks.add(target)
            stack.append(target)
            chunks.add(fallthrough)
            push_fallthrough()
        elif mnemonic == "bisl":
            # Indirect call: the target is a runtime value and is
            # not followed, but the resume site must dispatch.
            chunks.add(fallthrough)
            push_fallthrough()
        elif mnemonic == "bi":
            pass  # Indirect branch or return; target not guessed.
        else:
            push_fallthrough()

    return SpuProgram(segments=segments,
                      seeds=tuple(sorted(seeds)),
                      chunks=tuple(sorted(chunks)),
                      reachable=frozenset(reachable))


def lift_spu_program(segments, entry, dispatch_name="spu_dispatch"):
    """Generate lifted chunks plus a pc dispatcher for an image.

    The dispatcher runs until pc reaches the exit address the
    caller chose (the value put in the link register), a trap
    fires, or the step limit is hit.
    """
    program = discover_spu(segments, entry)
    out = [
        "// Generated by tools/recompile/spu_dispatch.py. Do not edit.",
        '#include "spu/spu_dma.hpp"',
        '#include "spu/spu_state.hpp"',
        "",
        "#include <bit>",
        "#include <cstdint>",
        "",
        "namespace lbp3::spu {",
        "",
    ]
    for seed in program.seeds:
        out.append(f"// seed 0x{seed:08x}")
    out.append("")
    for chunk in program.chunks:
        vaddr, words = next(
            (addr, seg_words) for addr, seg_words in program.segments
            if addr <= chunk < addr + 4 * len(seg_words))
        start = (chunk - vaddr) // 4
        out.append(lift_block(list(words[start:]), chunk,
                              f"chunk_{chunk:x}", standalone=False))
    out += [
        f"void {dispatch_name}(SpuState& s, LocalStore& store,",
        "                     std::uint32_t exit_pc,",
        "                     std::uint64_t max_steps = 1000000,",
        "                     SpuMfc* mfc = nullptr) {",
        "    for (std::uint64_t step = 0; step < max_steps; ++step) {",
        "        if (s.trapped || s.pc == exit_pc) return;",
        "        switch (s.pc) {",
    ]
    for chunk in program.chunks:
        out.append(f"        case 0x{chunk:x}u: "
                   f"chunk_{chunk:x}(s, store, mfc); break;")
    out += [
        "        default:",
        '            s.trap_named(s.pc, 0, "unknown_pc");',
        "            return;",
        "        }",
        "    }",
        "    if (!s.trapped && s.pc != exit_pc) {",
        '        s.trap_named(s.pc, 0, "dispatch_step_limit");',
        "    }",
        "}",
        "",
        "} // namespace lbp3::spu",
        "",
    ]
    return "\n".join(out)


def lift_image_dispatch(image, dispatch_name="spu_dispatch"):
    """Lift every executable segment of an extracted SPU image."""
    segments = []
    for segment in image.segments:
        if not segment.flags & 1:
            continue
        if segment.filesz % 4:
            raise ValueError(
                f"executable segment at {segment.vaddr:#x} has "
                f"{segment.filesz} file bytes, not a multiple of 4")
        code = image.data[segment.offset:
                          segment.offset + segment.filesz]
        words = struct.unpack(f">{len(code) // 4}I", code)
        segments.append((segment.vaddr, list(words)))
    if not segments:
        raise ValueError("image has no executable load segment")
    return lift_spu_program(segments, image.entry, dispatch_name)
