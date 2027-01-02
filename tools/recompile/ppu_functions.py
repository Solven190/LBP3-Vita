"""Function boundary discovery for PPU code, from evidence only.

Seeds are known entry points and direct call targets. A function's
extent is the set of instructions reachable from its seed by
fallthrough and direct branches; indirect branches are recorded, not
followed, because their target is a runtime value. A non-link branch
to another seed is a tail call and does not merge that function into
the caller. When two different functions branch to the same non-seed
target, that convergence point is a shared tail and becomes a seed of
its own. Falling through into another seed is a tail call to it, not
a merge: an entry point may fall into the next function. A jump table is recognised only from its full documented
pattern (bounds check, constant table base, scaled index, table
load, indirect branch through CTR); its entries then become labels
with the table as evidence. Discovery repeats until the seed set
stops growing, so boundaries never depend on processing order.
Import entries given as external are never decoded or merged: a
branch to one is recorded in import_targets, a call resumes after
it, and the dispatcher routes pc to the named service stub. An
import entry overlapping discovered code is a named error.
A function's extent is only the span of its reachable set: a cold
block may sit after other functions, and a branch into another
function's middle shares its tail. Neither is guessed ownership;
chunks are deduplicated by address and lifted to the next chunk
boundary, so shared instructions exist once. Nothing else is
guessed: an out-of-range or misaligned target, an unknown
instruction, and code falling off the image end are named errors.
"""
from dataclasses import dataclass

from ppu_decode import UnknownInstruction
from ppu_decode import decode as _decode_uncached

# Discovery re-walks every function on each fixed-point pass, so
# decoded instructions are cached by word and address. The cache
# is bounded by the image being discovered.
_decode_cache = {}


def decode(word, address):
    key = (word, address)
    instr = _decode_cache.get(key)
    if instr is None:
        instr = _decode_uncached(word, address)
        _decode_cache[key] = instr
    return instr


class DiscoveryError(Exception):
    def __init__(self, address, reason):
        self.address = address
        self.reason = reason
        super().__init__(f"discovery at 0x{address:08x}: {reason}")


@dataclass(frozen=True)
class JumpTable:
    site: int
    table: int
    count: int
    targets: tuple
    default: int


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
    jump_tables: tuple = ()
    import_targets: frozenset = frozenset()


@dataclass(frozen=True)
class Program:
    base: int
    end: int
    functions: tuple
    chunks: tuple
    external: tuple = ()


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


def _jump_table_at(words, base, end, site):
    """Match the documented jump-table pattern at a cmpli, or None.

    The nine contiguous instructions are: cmpli index, count-1;
    bc greater-than to the default; addis/addi building a constant
    table base; the index scaled by 4, either mulli by 4 or the
    rlwinm slwi form (sh=2, mb=0, me=29, no record); add forming
    the entry address; lwzx loading the target; mtctr; bcctr.
    Every register in the chain is distinct. A partial shape is
    not a table and returns None; a full shape with a bad table or
    entry is a named error, because the evidence says a table
    exists there.
    """
    start = (site - base) // 4
    if start + 9 > len(words):
        return None
    try:
        seq = [decode(words[start + i], site + 4 * i) for i in range(9)]
    except UnknownInstruction:
        return None
    names = [ins.mnemonic for ins in seq]
    if names[:4] != ["cmpli", "bc", "addis", "addi"] or \
            names[4] not in ("mulli", "rlwinm") or \
            names[5:] != ["add", "lwzx", "mtctr", "bcctr"]:
        return None
    cmp_ins, bc_ins, lis, addi, scale, add, lwzx, mtctr, bcctr = seq
    index = cmp_ins.ops["ra"]
    count = cmp_ins.ops["ui"] + 1
    if cmp_ins.ops.get("l"):
        return None
    if bc_ins.ops["bo"] != 12 or bc_ins.ops["lk"] or \
            bc_ins.ops["bi"] != cmp_ins.ops["bf"] * 4 + 1:
        return None
    table_reg = lis.ops["rt"]
    if lis.ops["ra"] or addi.ops["rt"] != table_reg or \
            addi.ops["ra"] != table_reg:
        return None
    offset_reg = scale.ops["rt"]
    if scale.ops["ra"] != index:
        return None
    if scale.mnemonic == "mulli":
        if scale.ops["si"] != 4:
            return None
    elif (scale.ops["sh"], scale.ops["mb"], scale.ops["me"]) != \
            (2, 0, 29):
        return None
    addr_reg = add.ops["rt"]
    if {add.ops["ra"], add.ops["rb"]} != {table_reg, offset_reg}:
        return None
    target_reg = lwzx.ops["rt"]
    if lwzx.ops["ra"] or lwzx.ops["rb"] != addr_reg:
        return None
    if mtctr.ops["rt"] != target_reg:
        return None
    if bcctr.ops["bo"] != 20 or bcctr.ops["bi"] or bcctr.ops["lk"]:
        return None
    if len({index, table_reg, offset_reg, addr_reg, target_reg}) != 5:
        return None

    table = ((lis.ops["si"] << 16) + addi.ops["si"]) & ((1 << 64) - 1)
    if table % 4:
        raise DiscoveryError(
            site, f"jump table at 0x{table:08x} is not 4-aligned")
    if not base <= table or table + 4 * count > end:
        raise DiscoveryError(
            site,
            f"jump table [0x{table:08x}, 0x{table + 4 * count:08x}) "
            f"is outside the image [0x{base:08x}, 0x{end:08x})")
    targets = []
    for i in range(count):
        entry = table + 4 * i
        target = words[(entry - base) // 4]
        _validate_target(entry, target, base, end,
                         f"jump table entry {i}")
        targets.append(target)
    return JumpTable(site=site, table=table, count=count,
                     targets=tuple(targets),
                     default=bc_ins.ops["li"])


def _discover_once(words, base, end, seeds, external=frozenset()):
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
        import_targets = set()
        jump_tables = {}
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
            if m == "cmpli":
                table = _jump_table_at(words, base, end, address)
                if table is not None:
                    jump_tables[address] = table
                    for target in table.targets:
                        if target in seeds and target != seed:
                            tails.add(target)
                        else:
                            labels.add(target)
                            stack.append(target)
            fallthrough = address + 4

            def push_fallthrough():
                if fallthrough >= end:
                    raise DiscoveryError(
                        address, "execution falls off the image end")
                if fallthrough in seeds and fallthrough != seed:
                    # Falling into another known function is a
                    # tail call to it, not a merge of the two.
                    tails.add(fallthrough)
                    branch_sources.setdefault(
                        fallthrough, set()).add(seed)
                    return
                stack.append(fallthrough)

            if m in ("b", "bl", "bc"):
                target = instr.ops["li"]
                if target in external:
                    # Import entry: the stub lives outside the lifted
                    # code, so it is never decoded or merged. A call
                    # resumes at the next instruction; the dispatcher
                    # routes pc to the named stub.
                    import_targets.add(target)
                    if instr.ops.get("lk"):
                        resumes.add(fallthrough)
                        push_fallthrough()
                    elif m == "bc":
                        push_fallthrough()
                    continue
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
            tail_calls=frozenset(tails),
            jump_tables=tuple(jump_tables[site]
                              for site in sorted(jump_tables)),
            import_targets=frozenset(import_targets)))
    return functions, call_targets, branch_sources


def discover_functions(words, base, entry_points,
                       external_entries=()):
    if base % 4:
        raise DiscoveryError(base, "image base is not 4-aligned")
    end = base + 4 * len(words)
    if not words:
        raise DiscoveryError(base, "empty image")

    external = frozenset(external_entries)
    for entry in sorted(external):
        if entry % 4:
            raise DiscoveryError(
                entry, "import entry is not 4-aligned")
    seeds = {}
    for entry in entry_points:
        if entry in external:
            raise DiscoveryError(
                entry, "entry point is an import entry, not code")
        _validate_target(entry, entry, base, end, "entry point")
        seeds.setdefault(entry, []).append("entry point")
    if not seeds:
        raise DiscoveryError(base, "no entry points given")

    while True:
        functions, call_targets, branch_sources = _discover_once(
            words, base, end, seeds, external)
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
                 tail_calls=f.tail_calls, jump_tables=f.jump_tables,
                 import_targets=f.import_targets)
        for f in functions]
    for func in functions:
        overlap = sorted(func.reachable & external)
        if overlap:
            raise DiscoveryError(
                overlap[0],
                "import entry overlaps discovered code in function "
                f"[0x{func.start:08x}, 0x{func.end:08x}); ownership "
                "is not guessed")
    functions.sort(key=lambda f: f.start)
    chunks = set()
    for func in functions:
        chunks.add(func.seed)
        chunks.update(a for a in func.labels
                      if func.start <= a < func.end)
        chunks.update(a for a in func.resume_sites
                      if func.start <= a < func.end)
    return Program(base=base, end=end, functions=tuple(functions),
                   chunks=tuple(sorted(chunks)),
                   external=tuple(sorted(external)))
