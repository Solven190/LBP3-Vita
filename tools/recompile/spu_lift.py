"""Lift decoded SPU instructions to readable C++20.

The generated function runs against lbp3::SpuState and LocalStore
(engine/spu/spu_state.hpp), plus the MFC channel/DMA model
(engine/spu/spu_dma.hpp) when the caller binds one; channel
access with no MFC bound traps by name. A branch outside the lifted block sets
pc and returns, so a caller can dispatch to the next chunk. An
instruction the decoder did not know becomes a named trap, never
a guess. Written from scratch; see docs/LAYOUT.md for the
reference decision.
"""
from spu_decode import UnknownInstruction, decode


def _reg(n):
    return f"s.reg[{n}]"


def _lanes(body):
    return ["for (int lane = 0; lane < 4; ++lane) {",
            f"    {body}",
            "}"]


def _emit(instr, targets, block=()):
    m = instr.mnemonic
    ops = instr.ops
    rt = _reg(ops["rt"]) if "rt" in ops else None

    if m == "lnop":
        return ["// lnop"]
    if m in ("il", "ila"):
        value = ops["imm"] & 0xFFFFFFFF
        return _lanes(f"{rt}[lane] = 0x{value:08x}u;")
    if m in ("ai", "sfi", "ori"):
        imm = ops["imm"] & 0xFFFFFFFF
        src = f"{_reg(ops['ra'])}[lane]"
        expr = {"ai": f"{src} + 0x{imm:08x}u",
                "sfi": f"0x{imm:08x}u - {src}",
                "ori": f"{src} | 0x{imm:08x}u"}[m]
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("a", "sf", "or"):
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        expr = {"a": f"{a} + {b}", "sf": f"{b} - {a}",
                "or": f"{a} | {b}"}[m]
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("fa", "fs", "fm"):
        # Host float arithmetic. SPU single precision has an
        # extended exponent range and flush behaviour that are
        # not modelled yet; exact Cell results are not claimed.
        a = f"std::bit_cast<float>({_reg(ops['ra'])}[lane])"
        b = f"std::bit_cast<float>({_reg(ops['rb'])}[lane])"
        oper = {"fa": "+", "fs": "-", "fm": "*"}[m]
        return _lanes(f"{rt}[lane] = std::bit_cast<std::uint32_t>("
                      f"{a} {oper} {b});")
    if m in ("lqd", "stqd"):
        ea = f"({_reg(ops['ra'])}[0] + {ops['disp']})"
        if m == "lqd":
            return [f"{{ auto v = spu_load_quadword(store, {ea});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  for (int lane = 0; lane < 4; ++lane) "
                    f"{rt}[lane] = (*v)[lane]; }}"]
        return [f"if (!spu_store_quadword(store, {ea}, {rt})) {{",
                f"    s.trap(0x{instr.address:x}, 0x{instr.word:08x}); "
                f"return; }}"]
    if m in ("rdch", "rchcnt", "wrch"):
        # 32-bit channels use the preferred slot; the other lanes
        # read as zero and are ignored on write, as documented.
        channel = ops["channel"]
        trap = (f"s.trap_named(0x{instr.address:x}, "
                f"0x{instr.word:08x}, "
                f"spu_dma_error_name(mfc->last_error())); return;")
        unavailable = (
            f"s.trap_named(0x{instr.address:x}, "
            f"0x{instr.word:08x}, \"channel_unavailable\"); return;")
        if m == "wrch":
            return [f"if (!mfc) {{ {unavailable} }}",
                    f"if (!mfc->write_channel({channel}, "
                    f"{rt}[0])) {{ {trap} }}"]
        if m == "rchcnt":
            return [f"if (!mfc) {{ {unavailable} }}",
                    f"{rt}[0] = mfc->channel_count({channel});",
                    f"{rt}[1] = {rt}[2] = {rt}[3] = 0;"]
        return [f"if (!mfc) {{ {unavailable} }}",
                f"{{ auto v = mfc->read_channel({channel});",
                f"  if (!v) {{ {trap} }}",
                f"  {rt}[0] = *v;",
                f"  {rt}[1] = {rt}[2] = {rt}[3] = 0; }}"]
    if m in ("br", "bra", "brsl", "brasl"):
        target = ops["target"]
        lines = []
        if m in ("brsl", "brasl"):
            lines += [f"{rt}[0] = 0x{instr.address + 4:x}u;",
                      f"{rt}[1] = {rt}[2] = {rt}[3] = 0;"]
        lines.append(f"goto L_{target:x};" if target in targets
                     else f"s.pc = 0x{target:x}u; return;")
        return lines
    if m in ("bi", "bisl"):
        # The target is read before the link write, so a bisl
        # whose link register is also the source still branches
        # to the address it held.
        lines = [f"{{ std::uint32_t target = {_reg(ops['ra'])}[0] & ~3u;"]
        if m == "bisl":
            lines += [f"  {rt}[0] = 0x{instr.address + 4:x}u;",
                      f"  {rt}[1] = {rt}[2] = {rt}[3] = 0;"]
        # An indirect target inside the block resumes there, so
        # call and return work within one lifted chunk; anything
        # else sets pc and returns for the caller to dispatch.
        lines.append("  switch (target) {")
        for address in sorted(block):
            lines.append(f"  case 0x{address:x}u: goto L_{address:x};")
        lines += ["  default: s.pc = target; return; } }"]
        return lines

    raise ValueError(f"no lift for {instr.mnemonic}")


def lift_block(words, base_address, function_name, standalone=True):
    """Generate one C++ function for a run of instruction words.

    With standalone=False only the function is emitted, for
    inclusion in a larger generated file that provides the header
    and namespace.
    """
    block = {base_address + 4 * i for i in range(len(words))}
    targets = set()
    for i, word in enumerate(words):
        try:
            instr = decode(word, base_address + 4 * i)
        except UnknownInstruction:
            continue
        if instr.mnemonic in ("br", "bra", "brsl", "brasl") and \
                instr.ops["target"] in block:
            targets.add(instr.ops["target"])
        if instr.mnemonic in ("bi", "bisl"):
            targets |= block
    out = []
    if standalone:
        out += [
            "// Generated by tools/recompile/spu_lift.py. Do not edit by hand.",
            '#include "spu/spu_dma.hpp"',
            '#include "spu/spu_state.hpp"',
            "",
            "#include <bit>",
            "#include <cstdint>",
            "",
            "namespace lbp3::spu {",
            "",
        ]
    out += [
        f"void {function_name}(SpuState& s, LocalStore& store,",
        "                      SpuMfc* mfc = nullptr) {",
        "    (void)store;",
        "    (void)mfc;",
    ]
    for i, word in enumerate(words):
        address = base_address + 4 * i
        if address in targets:
            out.append(f"L_{address:x}:")
        try:
            instr = decode(word, address)
        except UnknownInstruction:
            out.append(f"    // unknown instruction 0x{word:08x}")
            out.append(f"    s.trap(0x{address:x}, 0x{word:08x});")
            out.append("    return;")
            continue
        out.append(f"    // {instr.text()}")
        for line in _emit(instr, targets, block):
            out.append(f"    {line}")
    end = base_address + 4 * len(words)
    out += [f"    s.pc = 0x{end:x}u;", "}"]
    if standalone:
        out += ["", "} // namespace lbp3::spu"]
    out.append("")
    return "\n".join(out)
