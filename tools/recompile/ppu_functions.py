"""Function boundary discovery for PPU code, from evidence only.

Seeds are known entry points and direct call targets. A function's
extent is the set of instructions reachable from its seed by
fallthrough and direct branches; indirect branches are recorded, not
followed, because their target is a runtime value. A non-link branch
to another seed is a tail call and does not merge that function into
the caller. When two different functions branch to the same non-seed
target, that convergence point is a shared tail and becomes a seed of
its own. Discovery repeats until the seed set stops growing, so
boundaries never depend on processing order. Nothing else is guessed:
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
    tail_calls: frozenset = frozenset()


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


def _discover_once(words, base, end, seeds):
    """One pass over the current seeds.

    Returns (functions, call_targets, branch_sources): direct call
    targets found, and for each non-link branch target the set of
    function seeds that branch to it.
    """
    functions = []
    call_targets = {}
    branch_sources = {}
    for seed in seeds:
        reachable, labels, resumes, indirect, tails = \
            set(), set(), set(), set(), set()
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
                if instr.ops.get("lk"):
                    # A direct call: the target is a function seed and
                    # execution resumes at the next instruction. A call
                    # to the function's own seed is self-recursion.
                    labels.add(target)
                    resumes.add(fallthrough)
                    call_targets.setdefault(target, []).append(
                        f"call from 0x{address:08x}")
                    push_fallthrough()
                elif target in seeds and target != seed:
                    # Tail call to a known function: record it, do not
                    # merge the target into this function's extent.
                    tails.add(target)
                    branch_sources.setdefault(target, set()).add(seed)
                    if m == "bc":
                        push_fallthrough()
                else:
                    labels.add(target)
                    if target != seed:
                        branch_sources.setdefault(target, set()).add(seed)
                    stack.append(target)
                    if m == "bc":
                        push_fallthrough()
            elif m in ("blr", "bclr", "bcctr"):
                indirect.add(address)
                if instr.ops.get("lk"):
                    resumes.add(fallthrough)
                    push_fallthrough()
                elif not _always_taken(instr.ops["bo"]):
                    push_fallthrough()
            else:
                push_fallthrough()

        functions.append(Function(
            start=min(reachable), end=max(reachable) + 4, seed=seed,
            evidence=(), labels=frozenset(labels),
            resume_sites=frozenset(resumes),
            indirect_sites=frozenset(indirect),
            reachable=frozenset(reachable),
            tail_calls=frozenset(tails)))
    return functions, call_targets, branch_sources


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

    while True:
        functions, call_targets, branch_sources = _discover_once(
            words, base, end, seeds)
        grew = False
        for target, evidence in call_targets.items():
            if target not in seeds:
                seeds[target] = []
                grew = True
            for item in evidence:
                if item not in seeds[target]:
                    seeds[target].append(item)
        for target, sources in branch_sources.items():
            if target not in seeds and len(sources) >= 2:
                # Two functions converging on one target: the shared
                # tail starts exactly there, by evidence.
                seeds[target] = [
                    "shared tail from " + ", ".join(
                        f"0x{s:08x}" for s in sorted(sources))]
                grew = True
        if not grew:
            break

    functions = [
        Function(start=f.start, end=f.end, seed=f.seed,
                 evidence=tuple(seeds[f.seed]), labels=f.labels,
                 resume_sites=f.resume_sites,
                 indirect_sites=f.indirect_sites, reachable=f.reachable,
                 tail_calls=f.tail_calls)
        for f in functions]
    functions.sort(key=lambda f: f.start)
    for first, second in zip(functions, functions[1:]):
        if second.start < first.end:
            raise DiscoveryError(
                second.seed,
                f"function [0x{second.start:08x}, 0x{second.end:08x}) "
                f"overlaps [0x{first.start:08x}, 0x{first.end:08x}); "
                "shared code ownership is not guessed")
    chunks = set()
    for func in functions:
        chunks.add(func.seed)
        chunks.update(a for a in func.labels
                      if func.start <= a < func.end)
        chunks.update(a for a in func.resume_sites
                      if func.start <= a < func.end)
    return Program(base=base, end=end, functions=tuple(functions),
                   chunks=tuple(sorted(chunks)))
