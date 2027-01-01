"""Function boundary discovery for PPU code, from evidence only.

Seeds are known entry points and direct call targets. A function's
extent is the set of instructions reachable from its seed by
fallthrough and direct branches; indirect branches are recorded, not
followed, because their target is a runtime value. Nothing is guessed:
an out-of-range or misaligned target, an unknown instruction, code
falling off the image end, and overlapping functions are all named
errors.
"""
from dataclasses import dataclass

from ppu_decode import UnknownInstruction, decode


class DiscoveryError(Exception):
    def __init__(self, address, reason):
        self.address = address
        self.reason = reason
        super().__init__(f"discovery at 0x{address:08x}: {reason}")


@dataclass(frozen=True)
class Function:
    start: int
    end: int
    seed: int
    evidence: tuple
    labels: frozenset
    resume_sites: frozenset
    indirect_sites: frozenset
    reachable: frozenset


@dataclass(frozen=True)
class Program:
    base: int
    end: int
    functions: tuple
    chunks: tuple


def _validate_target(source, target, base, end, what):
    if target % 4:
        raise DiscoveryError(
            source, f"{what} target 0x{target:08x} is not 4-aligned")
    if not base <= target < end:
        raise DiscoveryError(
            source,
            f"{what} target 0x{target:08x} is outside the image "
            f"[0x{base:08x}, 0x{end:08x})")


def _always_taken(bo):
    # BO bit 4 ignores the condition, bit 2 ignores CTR.
    return bool(bo & 16) and bool(bo & 4)


def discover_functions(words, base, entry_points):
    if base % 4:
        raise DiscoveryError(base, "image base is not 4-aligned")
    end = base + 4 * len(words)
    if not words:
        raise DiscoveryError(base, "empty image")

    seeds = {}
    for entry in entry_points:
        _validate_target(entry, entry, base, end, "entry point")
        seeds.setdefault(entry, []).append("entry point")
    if not seeds:
        raise DiscoveryError(base, "no entry points given")

    functions = []
    done = set()
    queue = list(seeds)
    while queue:
        seed = queue.pop(0)
        if seed in done:
            continue
        done.add(seed)
        reachable, labels, resumes, indirect = set(), set(), set(), set()
        stack = [seed]
        while stack:
            address = stack.pop()
            if address in reachable:
                continue
            _validate_target(address, address, base, end, "reachable")
            word = words[(address - base) // 4]
            try:
                instr = decode(word, address)
            except UnknownInstruction:
                raise DiscoveryError(
                    address,
                    f"unknown instruction 0x{word:08x} blocks discovery")
            reachable.add(address)
            m = instr.mnemonic
            fallthrough = address + 4

            def push_fallthrough():
                if fallthrough >= end:
                    raise DiscoveryError(
                        address, "execution falls off the image end")
                stack.append(fallthrough)

            if m in ("b", "bl", "bc"):
                target = instr.ops["li"]
                _validate_target(address, target, base, end, "direct branch")
                labels.add(target)
                if instr.ops.get("lk"):
                    # A direct call: the target is a function seed and
                    # execution resumes at the next instruction.
                    resumes.add(fallthrough)
                    if target not in seeds:
                        seeds[target] = []
                        queue.append(target)
                    seeds[target].append(f"call from 0x{address:08x}")
                    push_fallthrough()
                elif m == "bc":
                    stack.append(target)
                    push_fallthrough()
                else:
                    stack.append(target)
            elif m in ("blr", "bclr", "bcctr"):
                indirect.add(address)
                if instr.ops.get("lk"):
                    resumes.add(fallthrough)
                    push_fallthrough()
                elif not _always_taken(instr.ops["bo"]):
                    push_fallthrough()
            else:
                push_fallthrough()

        start = min(reachable)
        func_end = max(reachable) + 4
        for other in functions:
            if start < other.end and other.start < func_end:
                raise DiscoveryError(
                    seed,
                    f"function [0x{start:08x}, 0x{func_end:08x}) overlaps "
                    f"[0x{other.start:08x}, 0x{other.end:08x}); "
                    "shared code ownership is not guessed")
        functions.append(Function(
            start=start, end=func_end, seed=seed,
            evidence=tuple(seeds[seed]), labels=frozenset(labels),
            resume_sites=frozenset(resumes),
            indirect_sites=frozenset(indirect),
            reachable=frozenset(reachable)))

    functions.sort(key=lambda f: f.start)
    chunks = set()
    for func in functions:
        chunks.add(func.seed)
        chunks.update(a for a in func.labels
                      if func.start <= a < func.end)
        chunks.update(a for a in func.resume_sites
                      if func.start <= a < func.end)
    return Program(base=base, end=end, functions=tuple(functions),
                   chunks=tuple(sorted(chunks)))
