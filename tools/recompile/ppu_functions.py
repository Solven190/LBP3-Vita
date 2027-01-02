"""Function boundary discovery for PPU code, from evidence only.

Seeds are known entry points and direct call targets, plus
function descriptors (OPD pairs) found in data by
scan_data_descriptors: an indirect call target no direct branch
names is still discovered from its descriptor. A descriptor seed
is soft evidence -- nothing proves the function is reachable --
so one whose extent cannot be discovered cleanly is refused by
name in refused_data_seeds instead of failing discovery, while
an entry point or a function a proven function calls is proven
reachable and fails hard; a descriptor seed only a soft
function calls stays soft. A soft function's direct callee is
seeded soft itself, recursively, so executing a descriptor
function does not stop at its first callee as an unknown pc;
only direct call (link) targets are seeded this way, never
branch targets or shared tails, a soft callee never proves
anything, and an undiscoverable one is refused by name exactly
like an undiscoverable descriptor seed. The closure is bounded:
soft_callee_limit caps how many addresses may be seeded by soft
calls, and the budget is spent by rank, not address order: a
callee more distinct soft callers name is seeded first (more
callers, more likely a real function), address only breaking
ties, so past the cap the lowest-ranked callees are the ones
refused by name, with their soft-caller count. An
execution-profile seed is an address a prior run demonstrably
reached, supplied as input data (never a hardcoded address):
that observation is stronger evidence than any soft ranking,
so it is seeded proven-reachable like an entry point, needs no
descriptor, overrides a soft refusal or the soft-callee limit
for its address, and hard-fails discovery if its extent cannot
be discovered cleanly, because execution already proved it
reachable; its direct callees are proven by it in turn.
Profile seeding is monotonic under the limit: profile-proven
functions and their direct-callee closure are exempt from
(additive to) soft_callee_limit, the budget counts only
soft-only admissions, a closure member seeded soft before the
profile chain reached it refunds its slot, limit refusals are
deferred and reconsidered as slots refund, and the soft
admissions of the profile-free run are reserved, so adding
profile seeds never removes a previously admitted soft
function; soft-only callees past the limit are still refused
by name. And
even without a cap each aligned address is seeded soft at most
once and a refused address is never seeded soft again, so the
seed set grows monotonically inside a finite image and
discovery terminates, cycles included. A function's
extent is the set of
instructions reachable from its seed by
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
    refused_data_seeds: tuple = ()
    # Addresses seeded soft because a soft function calls them
    # directly, whether they survived, were promoted to proven,
    # or were refused by name. Under a profile this may exceed
    # soft_callee_limit by the profile-closure members seeded
    # soft before the profile chain reached them: the limit
    # counts only the soft-only admissions among them.
    soft_callee_seeds: tuple = ()
    # Addresses seeded proven-reachable from an execution
    # profile: observed reached in a prior run.
    profile_seeds: tuple = ()


def scan_data_descriptors(words, base, exec_ranges, data_ranges,
                          toc=None, rebase=None):
    """Seed functions named by descriptors (OPD pairs) in data.

    A descriptor is two 32-bit words in a data range: a code
    address and a TOC address. It is evidence only when the code
    address is 4-aligned, lands in an executable range and
    decodes as an instruction, and the TOC word matches the
    known TOC (or, when no TOC is known, lands in a data range).
    A plain code pointer without the matching TOC word is not
    evidence: data words that happen to name code are common,
    and seeding them would invent functions. Stored words may
    name load addresses directly or, when rebase is given,
    virtual addresses rebase maps to load addresses; both forms
    are tried. Returns {code address: [evidence, ...]}.
    """
    end = base + 4 * len(words)

    def candidates(stored):
        found = {stored}
        if rebase is not None:
            rebased = rebase(stored)
            if rebased is not None:
                found.add(rebased)
        return found

    def in_ranges(address, ranges):
        return any(start <= address < stop for start, stop in ranges)

    seeds = {}
    for start, stop in data_ranges:
        address = max(start, base)
        address += -address % 4
        stop = min(stop, end)
        while address + 8 <= stop:
            index = (address - base) // 4
            for code in candidates(words[index]):
                if code % 4 or not base <= code < end or \
                        not in_ranges(code, exec_ranges):
                    continue
                try:
                    decode(words[(code - base) // 4], code)
                except UnknownInstruction:
                    continue
                toc_words = candidates(words[index + 1])
                if toc is not None:
                    toc_ok = toc in toc_words
                else:
                    toc_ok = any(in_ranges(word, data_ranges)
                                 for word in toc_words)
                if toc_ok:
                    seeds.setdefault(code, []).append(
                        f"descriptor at 0x{address:08x}")
            address += 4
    return seeds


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


def _offset_jump_table_at(words, base, end, site, toc):
    """Match the offset jump-table pattern at a cmpli, or None.

    The bounds check branches when not greater-than to a dispatch
    block; fallthrough is the default. The dispatch block is seven
    contiguous instructions: lwz loading the table base from a
    TOC slot (so the TOC must be known), rldic scaling the index
    by 4 (sh=2, mb=30), lwzx loading a signed offset, extsw,
    add of offset and table base, mtctr, bcctr. Entries are
    signed offsets from the table base. A partial shape returns
    None; a full shape with a bad table or entry is a named
    error, because the evidence says a table exists there.
    """
    if toc is None:
        return None
    start = (site - base) // 4
    if start + 2 > len(words):
        return None
    try:
        cmp_ins = decode(words[start], site)
        bc_ins = decode(words[start + 1], site + 4)
    except UnknownInstruction:
        return None
    if cmp_ins.mnemonic != "cmpli" or cmp_ins.ops.get("l"):
        return None
    if bc_ins.mnemonic != "bc" or bc_ins.ops["bo"] != 4 or \
            bc_ins.ops["lk"] or \
            bc_ins.ops["bi"] != cmp_ins.ops["bf"] * 4 + 1:
        return None
    index = cmp_ins.ops["ra"]
    count = cmp_ins.ops["ui"] + 1
    dispatch = bc_ins.ops["li"]
    dstart = (dispatch - base) // 4
    if dispatch % 4 or dstart < 0 or dstart + 7 > len(words):
        return None
    try:
        seq = [decode(words[dstart + i], dispatch + 4 * i)
               for i in range(7)]
    except UnknownInstruction:
        return None
    names = [ins.mnemonic for ins in seq]
    if names != ["lwz", "rldic", "lwzx", "extsw", "add",
                 "mtctr", "bcctr"]:
        return None
    lwz, scale, lwzx, extsw, add, mtctr, bcctr = seq
    table_reg = lwz.ops["rt"]
    if lwz.ops["ra"] != 2:
        return None
    slot = toc + lwz.ops["d"]
    if slot % 4 or not base <= slot < end:
        return None
    offset_reg = scale.ops["rt"]
    if scale.ops["ra"] != index or \
            (scale.ops["sh"], scale.ops["mb"]) != (2, 30):
        return None
    target_reg = lwzx.ops["rt"]
    if {lwzx.ops["ra"], lwzx.ops["rb"]} != {offset_reg, table_reg}:
        return None
    if extsw.ops["rt"] != target_reg or \
            extsw.ops["ra"] != target_reg:
        return None
    if add.ops["rt"] != target_reg or \
            {add.ops["ra"], add.ops["rb"]} != \
            {target_reg, table_reg}:
        return None
    if mtctr.ops["rt"] != target_reg:
        return None
    if bcctr.ops["bo"] != 20 or bcctr.ops["bi"] or bcctr.ops["lk"]:
        return None
    if len({index, table_reg, offset_reg, target_reg}) != 4:
        return None

    table = words[(slot - base) // 4]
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
        raw = words[(entry - base) // 4]
        offset = raw - (1 << 32) if raw >> 31 else raw
        target = table + offset
        _validate_target(entry, target, base, end,
                         f"jump table entry {i}")
        targets.append(target)
    return JumpTable(site=site, table=table, count=count,
                     targets=tuple(targets), default=site + 8)


def _offset_jump_table_rldicr_at(words, base, end, site, toc):
    """Match the rldicr offset jump-table pattern at a cmpli.

    A prologue may sit between the bounds check and dispatch:
    within a short window after the cmpli there is a branch
    greater-than to the default block, an rldicl copy of the
    index (sh=0, mb=32), and the dispatch sequence lwz loading
    the table base from a TOC slot, rldicr scaling the copy by
    4 (sh=2, mb=61), lwzx, extsw, add, mtctr, bcctr. Entries
    are signed offsets from the table base. A partial shape
    returns None; a full shape with a bad table or entry is a
    named error.
    """
    if toc is None:
        return None
    start = (site - base) // 4
    window = range(start + 1, min(start + 42, len(words)))
    try:
        cmp_ins = decode(words[start], site)
    except UnknownInstruction:
        return None
    if cmp_ins.mnemonic != "cmpli" or cmp_ins.ops.get("l"):
        return None
    index = cmp_ins.ops["ra"]
    count = cmp_ins.ops["ui"] + 1
    default = None
    copies = set()
    for at in window:
        try:
            ins = decode(words[at], base + 4 * at)
        except UnknownInstruction:
            continue
        if ins.mnemonic == "bc" and ins.ops["bo"] == 12 and \
                not ins.ops["lk"] and \
                ins.ops["bi"] == cmp_ins.ops["bf"] * 4 + 1:
            default = ins.ops["li"]
        if ins.mnemonic == "rldicl" and ins.ops["ra"] == index \
                and (ins.ops["sh"], ins.ops["mb"]) == (0, 32):
            copies.add(ins.ops["rt"])
    if default is None or not copies:
        return None
    for dstart in window:
        if dstart + 7 > len(words):
            break
        try:
            seq = [decode(words[dstart + i],
                          base + 4 * (dstart + i))
                   for i in range(7)]
        except UnknownInstruction:
            continue
        names = [ins.mnemonic for ins in seq]
        if names != ["lwz", "rldicr", "lwzx", "extsw", "add",
                     "mtctr", "bcctr"]:
            continue
        lwz, scale, lwzx, extsw, add, mtctr, bcctr = seq
        table_reg = lwz.ops["rt"]
        if lwz.ops["ra"] != 2:
            continue
        slot = toc + lwz.ops["d"]
        if slot % 4 or not base <= slot < end:
            continue
        offset_reg = scale.ops["rt"]
        if scale.ops["ra"] not in copies or \
                (scale.ops["sh"], scale.ops["mb"]) != (2, 61):
            continue
        target_reg = lwzx.ops["rt"]
        if {lwzx.ops["ra"], lwzx.ops["rb"]} != \
                {offset_reg, table_reg}:
            continue
        if extsw.ops["rt"] != target_reg or \
                extsw.ops["ra"] != target_reg:
            continue
        if add.ops["rt"] != target_reg or \
                {add.ops["ra"], add.ops["rb"]} != \
                {target_reg, table_reg}:
            continue
        if mtctr.ops["rt"] != target_reg:
            continue
        if bcctr.ops["bo"] != 20 or bcctr.ops["bi"] or \
                bcctr.ops["lk"]:
            continue
        if len({index, table_reg, offset_reg, target_reg}) != 4:
            continue
        table = words[(slot - base) // 4]
        if table % 4:
            raise DiscoveryError(
                site,
                f"jump table at 0x{table:08x} is not 4-aligned")
        if not base <= table or table + 4 * count > end:
            raise DiscoveryError(
                site,
                f"jump table [0x{table:08x}, "
                f"0x{table + 4 * count:08x}) is outside the image "
                f"[0x{base:08x}, 0x{end:08x})")
        targets = []
        for i in range(count):
            entry = table + 4 * i
            raw = words[(entry - base) // 4]
            offset = raw - (1 << 32) if raw >> 31 else raw
            target = table + offset
            _validate_target(entry, target, base, end,
                             f"jump table entry {i}")
            targets.append(target)
        return JumpTable(site=site, table=table, count=count,
                         targets=tuple(targets), default=default)
    return None


def _offset_jump_table_rlwinm_at(words, base, end, site, toc):
    """Match the rlwinm offset jump-table pattern at a cmpli.

    The bounds check compares a masked copy of the index: an
    rlwinm mask copy (sh=0, me=31) into the compared register
    sits just before the cmpli, or the compared register is
    scaled directly. A prologue may sit between the cmpli and
    the branch greater-than to the default; dispatch is seven
    contiguous instructions after that branch: lwz loading the
    table base from a TOC slot, rlwinm scaling the index
    source by 4 (sh=2, me=29, mb keeping only index bits, so
    the count must fit the kept bits), lwzx, extsw, add,
    mtctr, bcctr. Entries are signed offsets from the table
    base. A partial shape returns None; a full shape with a
    bad table or entry is a named error.
    """
    if toc is None:
        return None
    start = (site - base) // 4
    try:
        cmp_ins = decode(words[start], site)
    except UnknownInstruction:
        return None
    if cmp_ins.mnemonic != "cmpli" or cmp_ins.ops.get("l"):
        return None
    index = cmp_ins.ops["ra"]
    count = cmp_ins.ops["ui"] + 1
    # Index sources: the compared register itself, plus the
    # source of a mask copy into it just before the cmpli.
    sources = {index}
    for at in range(max(0, start - 8), start):
        try:
            ins = decode(words[at], base + 4 * at)
        except UnknownInstruction:
            continue
        if ins.mnemonic == "rlwinm" and ins.ops["rt"] == index \
                and ins.ops["sh"] == 0 and ins.ops["me"] == 31 \
                and ins.ops["mb"] >= 16:
            sources.add(ins.ops["ra"])
    window = range(start + 1, min(start + 42, len(words)))
    default = None
    branch_at = None
    for at in window:
        try:
            ins = decode(words[at], base + 4 * at)
        except UnknownInstruction:
            continue
        if ins.mnemonic == "bc" and ins.ops["bo"] == 12 and \
                not ins.ops["lk"] and \
                ins.ops["bi"] == cmp_ins.ops["bf"] * 4 + 1:
            default = ins.ops["li"]
            branch_at = at
            break
    if default is None:
        return None
    for dstart in range(branch_at + 1,
                        min(start + 42, len(words) - 6)):
        try:
            seq = [decode(words[dstart + i],
                          base + 4 * (dstart + i))
                   for i in range(7)]
        except UnknownInstruction:
            continue
        names = [ins.mnemonic for ins in seq]
        if names != ["lwz", "rlwinm", "lwzx", "extsw", "add",
                     "mtctr", "bcctr"]:
            continue
        lwz, scale, lwzx, extsw, add, mtctr, bcctr = seq
        table_reg = lwz.ops["rt"]
        if lwz.ops["ra"] != 2:
            continue
        slot = toc + lwz.ops["d"]
        if slot % 4 or not base <= slot < end:
            continue
        if scale.ops["ra"] not in sources or \
                scale.ops["sh"] != 2 or scale.ops["me"] != 29 or \
                not 14 <= scale.ops["mb"] <= 28 or \
                count > (1 << (30 - scale.ops["mb"])):
            continue
        offset_reg = scale.ops["rt"]
        target_reg = lwzx.ops["rt"]
        if {lwzx.ops["ra"], lwzx.ops["rb"]} != \
                {offset_reg, table_reg}:
            continue
        if extsw.ops["rt"] != target_reg or \
                extsw.ops["ra"] != target_reg:
            continue
        if add.ops["rt"] != target_reg or \
                {add.ops["ra"], add.ops["rb"]} != \
                {target_reg, table_reg}:
            continue
        if mtctr.ops["rt"] != target_reg:
            continue
        if bcctr.ops["bo"] != 20 or bcctr.ops["bi"] or \
                bcctr.ops["lk"]:
            continue
        if len({table_reg, offset_reg, target_reg}) != 3:
            continue
        table = words[(slot - base) // 4]
        if table % 4:
            raise DiscoveryError(
                site,
                f"jump table at 0x{table:08x} is not 4-aligned")
        if not base <= table or table + 4 * count > end:
            raise DiscoveryError(
                site,
                f"jump table [0x{table:08x}, "
                f"0x{table + 4 * count:08x}) is outside the image "
                f"[0x{base:08x}, 0x{end:08x})")
        targets = []
        for i in range(count):
            entry = table + 4 * i
            raw = words[(entry - base) // 4]
            offset = raw - (1 << 32) if raw >> 31 else raw
            target = table + offset
            _validate_target(entry, target, base, end,
                             f"jump table entry {i}")
            targets.append(target)
        return JumpTable(site=site, table=table, count=count,
                         targets=tuple(targets), default=default)
    return None


def _walk_function(words, base, end, seed, seeds, external,
                   call_targets, branch_sources, toc=None):
    """Walk one seed's reachable extent; DiscoveryError if blocked."""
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
            table = _jump_table_at(words, base, end, address) or \
                _offset_jump_table_at(words, base, end, address,
                                      toc) or \
                _offset_jump_table_rldicr_at(words, base, end,
                                             address, toc) or \
                _offset_jump_table_rlwinm_at(words, base, end,
                                             address, toc)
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
                    (seed, f"call from 0x{address:08x}"))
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
        elif m == "sc":
            # A blocking syscall yields at the sc and retries
            # it on resume, so the sc starts its own chunk and
            # the next instruction is a resume site.
            labels.add(address)
            resumes.add(fallthrough)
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

    return Function(
        start=min(reachable), end=max(reachable) + 4, seed=seed,
        evidence=(), labels=frozenset(labels),
        resume_sites=frozenset(resumes),
        indirect_sites=frozenset(indirect),
        reachable=frozenset(reachable),
        tail_calls=frozenset(tails),
        jump_tables=tuple(jump_tables[site]
                          for site in sorted(jump_tables)),
        import_targets=frozenset(import_targets))


def _discover_once(words, base, end, seeds, external=frozenset(),
                   soft=frozenset(), toc=None):
    """One pass over the current seeds.

    Returns (functions, call_targets, branch_sources, failures):
    direct call targets found as (caller seed, evidence) pairs,
    for each non-link branch target the set of function seeds
    that branch to it, and for each soft (descriptor) seed whose
    extent could not be discovered the error that blocked it. A
    blocked proven seed raises instead.
    """
    functions = []
    call_targets = {}
    branch_sources = {}
    failures = {}
    for seed in seeds:
        try:
            functions.append(_walk_function(
                words, base, end, seed, seeds, external,
                call_targets, branch_sources, toc=toc))
        except DiscoveryError as error:
            if seed not in soft:
                raise
            failures[seed] = error
    return functions, call_targets, branch_sources, failures


def discover_functions(words, base, entry_points,
                       external_entries=(), data_seeds=None,
                       soft_callee_limit=None, profile_seeds=(),
                       toc=None):
    """Discover functions from entry, descriptor and call evidence.

    profile_seeds are addresses observed reached in a prior
    run, supplied as input data: proven-reachable seeds that
    need no descriptor, override any soft refusal or limit for
    their address, and hard-fail if undiscoverable. Profile
    seeding is monotonic under the limit: profile-proven
    functions and their direct-callee closure are exempt from
    (additive to) the limit, the budget counts only soft-only
    admissions, and the profile-free run's soft admissions are
    reserved, so adding profile seeds never removes a
    previously admitted soft function.
    soft_callee_limit caps the number of soft-only addresses
    seeded soft as direct callees of soft functions; each pass
    admits its new callees ranked by distinct soft-caller
    count descending, address breaking ties, so soft-only
    callees past the cap are the lowest-ranked and are refused
    by name with their soft-caller count. None caps only by the
    image itself: each aligned address is seeded soft at most
    once and a refused address is never seeded soft again, so
    the closure terminates even on call cycles. A negative
    limit is a named error, never a silent zero. toc, when
    known, lets the offset jump-table pattern resolve its table
    base from the TOC slot it loads; without it that pattern is
    not guessed.
    """
    if soft_callee_limit is not None and soft_callee_limit < 0:
        raise DiscoveryError(
            base, f"soft callee limit {soft_callee_limit} is negative")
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

    # Profile seeds are proven reachable by observation, so
    # they join the proven seeds before any soft evidence is
    # weighed: a descriptor naming the same address only adds
    # evidence, the soft-callee limit never refuses one, and
    # an undiscoverable extent fails hard in the walk below.
    profile = tuple(sorted(set(profile_seeds or ())))
    for address in profile:
        if address in external:
            raise DiscoveryError(
                address, "profile seed is an import entry, "
                "not code")
        _validate_target(address, address, base, end,
                         "profile seed")
        evidence = "profile: observed reached in a prior run"
        if evidence not in seeds.setdefault(address, []):
            seeds[address].append(evidence)

    # Descriptor seeds are soft: proven reachable only once a
    # surviving function calls them. One naming an import entry
    # or outside the image is refused by name, never seeded.
    soft = {}
    refused = {}
    for address, evidence in sorted((data_seeds or {}).items()):
        if address in seeds:
            for item in evidence:
                if item not in seeds[address]:
                    seeds[address].append(item)
        elif address in external:
            refused[address] = str(DiscoveryError(
                address, "descriptor names an import entry, not code"))
        elif address % 4 or not base <= address < end:
            refused[address] = str(DiscoveryError(
                address, "descriptor code address is misaligned or "
                "outside the image"))
        else:
            soft[address] = list(evidence)
    soft_callee_seeds = set()

    # Monotonic profile seeding under a soft limit. The
    # profile-free run's soft admissions are reserved: seeded
    # soft from the start (they were seeds in that run's final
    # walk, so this splits nothing it did not) and counted
    # against the budget ahead of any soft-only callee only
    # the profile run surfaces, so adding profile seeds can
    # never displace one, whatever order candidates emerge in.
    # Profile-proven functions and their direct-callee closure
    # are exempt from the limit (additive to it): the budget
    # counts only soft-only admissions, a closure member
    # seeded soft before the profile chain reached it refunds
    # its slot, and limit refusals are deferred and
    # reconsidered as slots refund instead of refusing
    # permanently in an early pass. With no profile, or no
    # limit, none of this engages and the admission rule is
    # exactly the ranked budget above.
    baseline_soft = set()
    if profile and soft_callee_limit is not None:
        baseline_soft = set(discover_functions(
            words, base, entry_points,
            external_entries=external_entries,
            data_seeds=data_seeds,
            soft_callee_limit=soft_callee_limit,
            toc=toc).soft_callee_seeds)
        for address in sorted(baseline_soft):
            if address in seeds or address in refused:
                continue
            evidence = ("reserved soft admission from "
                        "profile-free run")
            if evidence not in soft.setdefault(address, []):
                soft[address].append(evidence)
            soft_callee_seeds.add(address)
    profile_closure = set(profile)
    deferred = {}
    last_candidates = set()

    while True:
        combined = {**soft, **seeds}
        functions, call_targets, branch_sources, failures = \
            _discover_once(words, base, end, combined, external,
                           soft=frozenset(soft), toc=toc)
        for func in functions:
            overlap = sorted(func.reachable & external)
            if overlap and func.seed in soft:
                failures.setdefault(func.seed, DiscoveryError(
                    overlap[0],
                    "import entry overlaps discovered code in "
                    f"function [0x{func.start:08x}, "
                    f"0x{func.end:08x}); ownership is not guessed"))
        changed = False
        for target, calls in call_targets.items():
            # Only a proven caller proves the target reachable.
            # A soft caller's direct callee is seeded soft
            # below, never proven by the soft call alone.
            proven = [item for caller, item in calls
                      if caller in seeds]
            if not proven:
                continue
            if any(caller in profile_closure
                   for caller, _ in calls):
                # Direct callee of a profile-proven function:
                # in the exempt closure, refunding any soft
                # slot it was seeded through earlier.
                profile_closure.add(target)
            if target in soft:
                seeds[target] = soft.pop(target)
                changed = True
            elif target not in seeds:
                seeds[target] = []
                refused.pop(target, None)
                changed = True
            deferred.pop(target, None)
            for item in proven:
                if item not in seeds[target]:
                    seeds[target].append(item)
        for target, sources in branch_sources.items():
            proven = {s for s in sources if s in seeds}
            if len(proven) < 2 or target in seeds:
                continue
            # Two proven functions converging on one target: the
            # shared tail starts exactly there, by evidence.
            # Convergence inside descriptor functions seeds
            # nothing: the target is a label in their extents,
            # and seeding every convergence point would split
            # functions without evidence any is an entry.
            evidence = "shared tail from " + ", ".join(
                f"0x{s:08x}" for s in sorted(proven))
            if proven & profile_closure:
                # A shared tail a profile-proven function
                # branches to is profile-proven in turn, so
                # its direct callees join the exempt closure.
                profile_closure.add(target)
            seeds[target] = soft.pop(target, [])
            refused.pop(target, None)
            deferred.pop(target, None)
            if evidence not in seeds[target]:
                seeds[target].append(evidence)
            changed = True
        # Direct callees of surviving soft functions are seeded
        # soft themselves, ranked by how many distinct soft
        # callers name them, most first, address breaking ties:
        # a callee many soft functions call is more likely a
        # real function than one a single soft function calls,
        # so a limit spends its budget on the likeliest and
        # refuses the lowest-ranked, deterministically, instead
        # of whichever addresses happen to come first. A callee
        # of a soft function that failed this pass is not
        # seeded: its only evidence chain is broken. A target
        # already proven, soft or refused is never seeded soft
        # again, which bounds the closure by the aligned
        # addresses in the image; past soft_callee_limit the
        # callee is refused by name with its soft-caller count.
        # A soft callee promoted by a proven caller above is
        # already in seeds and fails hard if undiscoverable.
        # Under a profile the budget counts only soft-only
        # admissions: profile-closure members are exempt, the
        # profile-free admissions are reserved ahead of new
        # soft-only callees, and a limit refusal is deferred
        # and reconsidered each pass as closure refunds free
        # slots, refused by name only at the fixed point.
        candidates = []
        for target, calls in call_targets.items():
            soft_callers = {caller for caller, _ in calls
                            if caller in soft
                            and caller not in failures}
            if not soft_callers or target in seeds or \
                    target in refused:
                continue
            soft_calls = sorted(
                f"soft {item}" for caller, item in calls
                if caller in soft_callers)
            candidates.append(
                (-len(soft_callers), target, soft_calls))
        last_candidates = {target for _, target, _ in candidates}
        # Soft-only admissions claimed so far: every reserved
        # profile-free admission counts unless the profile
        # closure has exempted it, so a new soft-only callee
        # may spend only budget no reserved admission holds
        # and can never displace one.
        counted = len((soft_callee_seeds | baseline_soft)
                      - profile_closure)
        for neg_callers, target, soft_calls in sorted(candidates):
            if target in soft:
                for item in soft_calls:
                    if item not in soft[target]:
                        soft[target].append(item)
                deferred.pop(target, None)
                continue
            exempt = target in profile_closure
            reserved_target = target in baseline_soft
            if soft_callee_limit is not None and not exempt \
                    and not reserved_target and \
                    counted >= soft_callee_limit:
                callers = -neg_callers
                refusal = str(DiscoveryError(
                    target,
                    f"soft callee limit {soft_callee_limit} "
                    f"reached; {soft_calls[0]} not seeded "
                    f"({callers} soft caller"
                    f"{'s' if callers != 1 else ''})"))
                if profile:
                    deferred[target] = refusal
                else:
                    refused[target] = refusal
                continue
            soft[target] = soft_calls
            soft_callee_seeds.add(target)
            deferred.pop(target, None)
            if not exempt and not reserved_target:
                counted += 1
            changed = True
        for seed, error in failures.items():
            if seed in soft:
                # Not proven reachable and not discoverable: left
                # undiscovered, named, exactly as if the
                # descriptor had never been scanned. A seed
                # promoted above stays proven and fails hard on
                # the next pass.
                refused[seed] = str(error)
                del soft[seed]
                deferred.pop(seed, None)
                changed = True
        if not changed:
            break
    # Deferred limit refusals that survived to the fixed point
    # are refused by name with their latest soft-caller count;
    # one whose candidate disappeared (proven, admitted or its
    # soft callers gone) is not refused at all.
    for target in sorted(deferred):
        if target in last_candidates and target not in soft \
                and target not in seeds and target not in refused:
            refused[target] = deferred[target]
    seeds = {**soft, **seeds}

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
        # Only addresses this function can actually execute from
        # become chunks. A label or resume site inside the span
        # but outside the reachable set names other code (a
        # refused callee of a soft caller, a tail
        # into another seed); that code gets a chunk from its
        # own function if it was discovered, and otherwise
        # stays an honest unknown_pc, never an ownerless chunk.
        chunks.update(a for a in func.labels
                      if a in func.reachable)
        chunks.update(a for a in func.resume_sites
                      if a in func.reachable)
    return Program(base=base, end=end, functions=tuple(functions),
                   chunks=tuple(sorted(chunks)),
                   external=tuple(sorted(external)),
                   refused_data_seeds=tuple(sorted(refused.items())),
                   soft_callee_seeds=tuple(
                       sorted(soft_callee_seeds)),
                   profile_seeds=profile)
