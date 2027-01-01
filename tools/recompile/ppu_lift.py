"""Lift decoded PPU instructions to readable C++20.

The generated function runs against lbp3::PpuState and GuestMemory
(engine/guest/ppu_state.hpp). A branch outside the lifted block sets
pc and returns, so a caller can dispatch to the next function. An
instruction the decoder did not know becomes a named trap, never a
guess. Written from scratch; see docs/LAYOUT.md for the reference
decision.
"""
from ppu_decode import UnknownInstruction, decode


def _gpr(n):
    return f"s.gpr[{n}]"


def _src_ra(ops):
    # r0 as a base or addi source means literal zero.
    return _gpr(ops["ra"]) if ops["ra"] else "0"


def _ea(ops, disp_key="d"):
    return f"({_src_ra(ops)} + {ops[disp_key]})"


def _branch_condition(bo, bi):
    """C++ condition for a BO/BI pair, with the CTR decrement first."""
    lines = []
    if not bo & 4:
        lines.append("s.ctr -= 1;")
    ctr_ok = "true" if bo & 4 else \
        f"((s.ctr != 0) != {'true' if bo & 2 else 'false'})"
    if bo & 16:
        cond_ok = "true"
    else:
        bit = {0: f"(s.cr[{bi // 4}] < 0)", 1: f"(s.cr[{bi // 4}] > 0)",
               2: f"(s.cr[{bi // 4}] == 0)", 3: "false"}[bi % 4]
        cond_ok = bit if bo & 8 else f"!{bit}"
    return lines, f"({ctr_ok} && {cond_ok})"


def _emit(instr, targets):
    m = instr.mnemonic.rstrip(".")
    ops = instr.ops
    rt = _gpr(ops["rt"]) if "rt" in ops else None
    record = instr.mnemonic.endswith(".")
    lines = []

    def done(expr_lines):
        if record:
            expr_lines = expr_lines + [f"s.record({rt});"]
        return expr_lines

    if m == "nop":
        return ["// nop"]
    if m == "addi":
        return [f"{rt} = {_src_ra(ops)} + {ops['si']};"]
    if m == "addis":
        return [f"{rt} = {_src_ra(ops)} + ({ops['si']}LL << 16);"]
    if m in ("ori", "oris", "xori", "xoris", "andi", "andis"):
        value = ops["ui"] << 16 if m.endswith("s") else ops["ui"]
        oper = {"ori": "|", "oris": "|", "xori": "^", "xoris": "^",
                "andi": "&", "andis": "&"}[m]
        return done([f"{rt} = {_gpr(ops['ra'])} {oper} {value}ULL;"])
    if m == "rlwinm":
        # 32-bit rotate and mask; the upper half of the destination
        # is zeroed. The mask is folded here from mb/me.
        mask = 0
        for bit in range(32):
            if ops["mb"] <= ops["me"]:
                inside = ops["mb"] <= bit <= ops["me"]
            else:
                inside = bit >= ops["mb"] or bit <= ops["me"]
            if inside:
                mask |= 1 << (31 - bit)
        sh = ops["sh"]
        lines = [
            f"{{ std::uint32_t v = static_cast<std::uint32_t>("
            f"{_gpr(ops['ra'])});",
            f"  v = (v << {sh}) | (v >> {(32 - sh) & 31});",
            f"  {rt} = v & 0x{mask:08x}u; }}",
        ]
        if record:
            lines.append(f"s.record32({rt});")
        return lines
    if m == "mulli":
        return [f"{rt} = static_cast<std::uint64_t>("
                f"static_cast<std::int64_t>({_gpr(ops['ra'])}) * {ops['si']});"]
    if m in ("cmpi", "cmpli", "cmp", "cmpl"):
        bf = ops["bf"]
        wide = ops.get("l", 0)
        if m == "cmpi":
            a = _gpr(ops["ra"]) if wide else \
                f"static_cast<std::uint32_t>({_gpr(ops['ra'])})"
            return [f"s.set_cr({bf}, static_cast<std::int64_t>({a}), "
                    f"{ops['si']});"]
        if m == "cmpli":
            a = _gpr(ops["ra"]) if wide else \
                f"static_cast<std::uint32_t>({_gpr(ops['ra'])})"
            return [f"s.set_cr_unsigned({bf}, {a}, {ops['ui']}ULL);"]
        if m == "cmp":
            a = _gpr(ops["ra"]) if wide else \
                f"static_cast<std::int32_t>({_gpr(ops['ra'])})"
            b = _gpr(ops["rb"]) if wide else \
                f"static_cast<std::int32_t>({_gpr(ops['rb'])})"
            return [f"s.set_cr({bf}, static_cast<std::int64_t>({a}), "
                    f"static_cast<std::int64_t>({b}));"]
        a = _gpr(ops["ra"]) if wide else \
            f"static_cast<std::uint32_t>({_gpr(ops['ra'])})"
        b = _gpr(ops["rb"]) if wide else \
            f"static_cast<std::uint32_t>({_gpr(ops['rb'])})"
        return [f"s.set_cr_unsigned({bf}, {a}, {b});"]

    loads = {"lbz": 1, "lhz": 2, "lwz": 4, "ld": 8}
    stores = {"stb": 1, "sth": 2, "stw": 4, "std": 8}
    if m in loads or m in stores:
        size = loads.get(m) or stores[m]
        ea = _ea(ops, "ds" if m in ("ld", "std") else "d")
        if m in loads:
            return [f"{{ auto v = guest_load(memory, {ea}, {size});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  {rt} = *v; }}"]
        return [f"if (!guest_store(memory, {ea}, {rt}, {size})) {{",
                f"    s.trap(0x{instr.address:x}, 0x{instr.word:08x}); "
                f"return; }}"]
    if m in ("lbzx", "lwzx", "stbx", "stwx"):
        size = 1 if m in ("lbzx", "stbx") else 4
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        if m in ("lbzx", "lwzx"):
            return [f"{{ auto v = guest_load(memory, {ea}, {size});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  {rt} = *v; }}"]
        return [f"if (!guest_store(memory, {ea}, {rt}, {size})) {{",
                f"    s.trap(0x{instr.address:x}, 0x{instr.word:08x}); "
                f"return; }}"]

    if m in ("mflr", "mfctr"):
        return [f"{rt} = s.{m[2:]};"]
    if m in ("mtlr", "mtctr"):
        return [f"s.{m[2:]} = {rt};"]

    ra = _gpr(ops["ra"]) if "ra" in ops else "0"
    rb = _gpr(ops.get("rb", 0))
    x_ops = {
        "add": f"{rt} = {ra} + {rb};",
        "subf": f"{rt} = {rb} - {ra};",
        "and": f"{rt} = {ra} & {rb};",
        "or": f"{rt} = {ra} | {rb};",
        "xor": f"{rt} = {ra} ^ {rb};",
        "nand": f"{rt} = ~({ra} & {rb});",
        "nor": f"{rt} = ~({ra} | {rb});",
        "mullw": f"{rt} = static_cast<std::uint64_t>("
                 f"static_cast<std::int64_t>(static_cast<std::int32_t>({ra}))"
                 f" * static_cast<std::int32_t>({rb}));",
        "slw": f"{rt} = ({rb} & 63) < 32 ? static_cast<std::uint32_t>("
               f"{ra} << ({rb} & 31)) : 0;",
        "srw": f"{rt} = ({rb} & 63) < 32 ? static_cast<std::uint32_t>("
               f"{ra}) >> ({rb} & 31) : 0;",
        "sraw": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                f"static_cast<std::int32_t>({ra}) >> "
                f"(({rb} & 63) < 32 ? ({rb} & 31) : 31)));",
    }
    if m in x_ops:
        return done([x_ops[m]])

    if m in ("b", "bl", "bc"):
        target = ops["li"]
        if ops.get("lk"):
            lines.append(f"s.lr = 0x{instr.address + 4:x};")
        jump = (f"goto L_{target:x};" if target in targets
                else f"s.pc = 0x{target:x}; return;")
        if m == "bc":
            pre, cond = _branch_condition(ops["bo"], ops["bi"])
            lines += pre
            lines.append(f"if {cond} {{ {jump} }}")
        else:
            lines.append(jump)
        return lines

    if m in ("blr", "bclr", "bcctr"):
        if ops.get("lk"):
            lines.append(f"s.lr = 0x{instr.address + 4:x};")
        dest = "s.lr" if m in ("blr", "bclr") else "s.ctr"
        jump = f"s.pc = {dest}; return;"
        if m == "blr":
            lines.append(jump)
        else:
            pre, cond = _branch_condition(ops["bo"], ops["bi"])
            lines += pre
            lines.append(f"if {cond} {{ {jump} }}")
        return lines

    raise ValueError(f"no lift for {instr.mnemonic}")


def lift_block(words, base_address, function_name, standalone=True,
               external=frozenset()):
    """Generate one C++ function for a run of instruction words.

    With standalone=False only the function is emitted, for inclusion
    in a larger generated file that provides the header and namespace.
    """
    block = {base_address + 4 * i for i in range(len(words))}
    targets = set()
    for i, word in enumerate(words):
        try:
            instr = decode(word, base_address + 4 * i)
        except UnknownInstruction:
            continue
        if instr.mnemonic in ("b", "bl", "bc") and \
                instr.ops["li"] in block and instr.ops["li"] not in external:
            targets.add(instr.ops["li"])
    out = []
    if standalone:
        out += [
            "// Generated by tools/recompile/ppu_lift.py. Do not edit by hand.",
            '#include "guest/ppu_state.hpp"',
            "",
            "namespace lbp3::guest {",
            "",
        ]
    out += [
        f"void {function_name}(PpuState& s, GuestMemory& memory) {{",
        "    (void)memory;",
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
        for line in _emit(instr, targets):
            out.append(f"    {line}")
    end = base_address + 4 * len(words)
    out += [f"    s.pc = 0x{end:x};", "}"]
    if standalone:
        out += ["", "} // namespace lbp3::guest"]
    out.append("")
    return "\n".join(out)
