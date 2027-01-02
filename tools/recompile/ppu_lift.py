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
        bit = f"s.cr_bit({bi})"
        cond_ok = bit if bo & 8 else f"!{bit}"
    return lines, f"({ctr_ok} && {cond_ok})"


def _vmx_elem(ops, size, body, sources=("vra", "vrb")):
    """Elementwise VMX lift over byte/halfword/word elements.

    Sources are snapshotted first, so the destination may alias a
    source. The body sees raw elements x, y (and z for a third
    source) as uint32_t, sign-extended xs, ys, zs as int32_t, and
    must set uint32_t v to the raw result element; it may set
    s.vscr_sat. Lane 0 is the leftmost element.
    """
    per_lane = 4 // size
    bits = 8 * size
    mask = (1 << bits) - 1
    lines = ["{"]
    for name, key in zip("abcz", sources):
        reg = ops[key]
        lines.append(
            f"  std::uint32_t {name}[4] = {{s.vr[{reg}][0], "
            f"s.vr[{reg}][1], s.vr[{reg}][2], s.vr[{reg}][3]}};")
    lines.append("  std::uint32_t r[4] = {0, 0, 0, 0};")
    lines.append(f"  for (int i = 0; i < {16 // size}; ++i) {{")
    for name in "xyz"[:len(sources)]:
        src = "abc"[ "xyz".index(name)]
        lines.append(
            f"      std::uint32_t {name} = ({src}[i / {per_lane}]"
            f" >> (({per_lane - 1} - i % {per_lane}) * {bits}))"
            f" & 0x{mask:x}u;")
        lines.append(
            f"      std::int32_t {name}s = static_cast<std::int32_t>"
            f"({name} << {32 - bits}) >> {32 - bits};")
        lines.append(f"      (void){name}; (void){name}s;")
    for line in body:
        lines.append(f"      {line}")
    lines.append(
        f"      r[i / {per_lane}] |= (v & 0x{mask:x}u)"
        f" << (({per_lane - 1} - i % {per_lane}) * {bits});")
    lines.append("  }")
    lines.append("  for (int lane = 0; lane < 4; ++lane)")
    lines.append(f"      s.vr[{ops['vrt']}][lane] = r[lane];")
    lines.append("}")
    return lines


# Elementwise VMX semantics: mnemonic -> (element size, body).
# The body contract is _vmx_elem's. Saturating forms set
# s.vscr_sat when a result clamps.
def _vmx_maxmin():
    table = {}
    for name, size, signed in (
            ("vmaxub", 1, False), ("vmaxuh", 2, False),
            ("vmaxuw", 4, False), ("vmaxsb", 1, True),
            ("vmaxsh", 2, True), ("vmaxsw", 4, True),
            ("vminub", 1, False), ("vminuh", 2, False),
            ("vminuw", 4, False), ("vminsb", 1, True),
            ("vminsh", 2, True), ("vminsw", 4, True)):
        a, b = ("xs", "ys") if signed else ("x", "y")
        pick = ">" if name.startswith("vmax") else "<"
        table[name] = (size, [
            f"std::uint32_t v = ({a} {pick} {b}) ? x : y;"])
    return table


def _vmx_addsub():
    table = {}
    for name, size in (("vaddubm", 1), ("vadduhm", 2),
                       ("vadduwm", 4)):
        table[name] = (size, ["std::uint32_t v = x + y;"])
    for name, size in (("vsububm", 1), ("vsubuhm", 2),
                       ("vsubuwm", 4)):
        table[name] = (size, ["std::uint32_t v = x - y;"])
    for name, size in (("vaddubs", 1), ("vadduhs", 2),
                       ("vadduws", 4)):
        mask = (1 << (8 * size)) - 1
        table[name] = (size, [
            "std::uint64_t wide = std::uint64_t(x) + y;",
            f"if (wide > 0x{mask:x}u) {{ s.vscr_sat = true;"
            f" wide = 0x{mask:x}u; }}",
            "std::uint32_t v = static_cast<std::uint32_t>(wide);"])
    for name, size in (("vsububs", 1), ("vsubuhs", 2),
                       ("vsubuws", 4)):
        table[name] = (size, [
            "if (x < y) s.vscr_sat = true;",
            "std::uint32_t v = x >= y ? x - y : 0;"])
    for name, size, sign in (("vaddsbs", 1, "+"), ("vaddshs", 2, "+"),
                             ("vaddsws", 4, "+"),
                             ("vsubsbs", 1, "-"), ("vsubshs", 2, "-"),
                             ("vsubsws", 4, "-")):
        bits = 8 * size
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        table[name] = (size, [
            f"std::int64_t wide = std::int64_t(xs) {sign} ys;",
            f"if (wide < {lo}) {{ s.vscr_sat = true; wide = {lo}; }}",
            f"if (wide > {hi}) {{ s.vscr_sat = true; wide = {hi}; }}",
            "std::uint32_t v = static_cast<std::uint32_t>(wide);"])
    table["vaddcuw"] = (4, [
        "std::uint32_t v = static_cast<std::uint32_t>("
        "(std::uint64_t(x) + y) >> 32);"])
    # Carry out of x + ~y + 1 per word: 1 when no borrow.
    table["vsubcuw"] = (4, ["std::uint32_t v = x >= y ? 1 : 0;"])
    return table


_VMX_ELEM_OPS = _vmx_maxmin()
_VMX_ELEM_OPS.update(_vmx_addsub())
def _vmx_shifts():
    table = {}
    for name, size in (("vrlb", 1), ("vrlh", 2), ("vrlw", 4),
                       ("vslb", 1), ("vslh", 2), ("vslw", 4),
                       ("vsrb", 1), ("vsrh", 2), ("vsrw", 4),
                       ("vsrab", 1), ("vsrah", 2), ("vsraw", 4)):
        bits = 8 * size
        count = f"(y & {bits - 1})"
        if name.startswith("vrl"):
            expr = (f"((x << {count}) | "
                    f"(x >> (({bits} - {count}) & {bits - 1})))")
        elif name.startswith("vsl"):
            expr = f"(x << {count})"
        elif name.startswith("vsra"):
            expr = (f"static_cast<std::uint32_t>"
                    f"(xs >> {count})")
        else:
            expr = f"(x >> {count})"
        table[name] = (size, [f"std::uint32_t v = {expr};"])
    return table


_VMX_ELEM_OPS.update(_vmx_shifts())
_VMX_ELEM_OPS.update({
    "vand": (4, ["std::uint32_t v = x & y;"]),
    "vandc": (4, ["std::uint32_t v = x & ~y;"]),
    "vxor": (4, ["std::uint32_t v = x ^ y;"]),
    "vnor": (4, ["std::uint32_t v = ~(x | y);"]),
})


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
    if m == "sc":
        # System call: number in r11, dispatched through the
        # handler the dispatcher installs; without a bound kernel
        # it traps by name instead of guessing a result.
        return [f"s.pc = 0x{instr.address & 0xFFFFFFFF:x};",
                "if (s.syscall_handler) {",
                "    s.syscall_handler(s, memory);",
                "} else {",
                f"    s.trap_named(0x{instr.address:x}, "
                f"0x{instr.word:08x}, \"syscall\");",
                "    return;",
                "}",
                # Blocking wait: pc stays at the sc, which is
                # its own chunk, so resume retries the wait.
                "if (s.yielded) return;"]
    if m == "addi":
        return [f"{rt} = {_src_ra(ops)} + {ops['si']};"]
    if m == "addis":
        return [f"{rt} = {_src_ra(ops)} + ({ops['si']}LL << 16);"]
    if m in ("ori", "oris", "xori", "xoris", "andi", "andis"):
        value = ops["ui"] << 16 if m.endswith("s") else ops["ui"]
        oper = {"ori": "|", "oris": "|", "xori": "^", "xoris": "^",
                "andi": "&", "andis": "&"}[m]
        return done([f"{rt} = {_gpr(ops['ra'])} {oper} {value}ULL;"])
    if m in ("rlwinm", "rlwnm", "rlwimi"):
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
        if m == "rlwnm":
            sh_expr = f"({_gpr(ops['rb'])} & 31)"
            rot = (f"(v << {sh_expr}) | "
                   f"(v >> ((32 - {sh_expr}) & 31))")
        else:
            sh = ops["sh"]
            rot = f"(v << {sh}) | (v >> {(32 - sh) & 31})"
        if m == "rlwimi":
            result = (f"(static_cast<std::uint32_t>({rt}) "
                      f"& ~0x{mask:08x}u) | (v & 0x{mask:08x}u)")
        else:
            result = f"v & 0x{mask:08x}u"
        lines = [
            f"{{ std::uint32_t v = static_cast<std::uint32_t>("
            f"{_gpr(ops['ra'])});",
            f"  v = {rot};",
            f"  {rt} = {result}; }}",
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
                f"static_cast<std::int32_t>({_gpr(ops['ra'])})"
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

    if m == "stfiwx":
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        return [f"if (!guest_store(memory, {ea}, "
                f"static_cast<std::uint32_t>"
                f"(std::bit_cast<std::uint64_t>"
                f"(s.fpr[{ops['frt']}])), 4)) {{",
                f"    s.trap(0x{instr.address:x}, "
                f"0x{instr.word:08x}); return; }}"]

    if m in ("lfsx", "lfsux", "lfdx", "lfdux",
             "stfsx", "stfsux", "stfdx", "stfdux"):
        size = 4 if "fs" in m else 8
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        frt = f"s.fpr[{ops['frt']}]"
        if m.endswith("ux") and not ops["ra"]:
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"update_ra_zero\");",
                    "return;"]
        if m.startswith("l"):
            convert = ("static_cast<double>(std::bit_cast<float>"
                       "(static_cast<std::uint32_t>(*v)))"
                       if size == 4 else "std::bit_cast<double>(*v)")
            lines = [f"{{ auto v = guest_load(memory, {ea}, {size});",
                     f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}",
                     f"  {frt} = {convert}; }}"]
        else:
            value = (f"std::bit_cast<std::uint32_t>"
                     f"(static_cast<float>({frt}))" if size == 4
                     else f"std::bit_cast<std::uint64_t>({frt})")
            lines = [f"if (!guest_store(memory, {ea}, {value}, "
                     f"{size})) {{",
                     f"    s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}"]
        if m.endswith("ux"):
            lines.append(f"{_gpr(ops['ra'])} = {ea};")
        return lines

    if m in ("lfs", "lfd", "stfs", "stfd"):
        size = 4 if m in ("lfs", "stfs") else 8
        ea = _ea(ops)
        frt = f"s.fpr[{ops['frt']}]"
        if m == "lfs":
            return [f"{{ auto v = guest_load(memory, {ea}, {size});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  {frt} = static_cast<double>(std::bit_cast<float>("
                    f"static_cast<std::uint32_t>(*v))); }}"]
        if m == "lfd":
            return [f"{{ auto v = guest_load(memory, {ea}, {size});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  {frt} = std::bit_cast<double>(*v); }}"]
        value = (f"std::bit_cast<std::uint32_t>(static_cast<float>({frt}))"
                 if m == "stfs" else f"std::bit_cast<std::uint64_t>({frt})")
        return [f"if (!guest_store(memory, {ea}, {value}, {size})) {{",
                f"    s.trap(0x{instr.address:x}, 0x{instr.word:08x}); "
                f"return; }}"]

    if m in ("fadd", "fsub", "fdiv", "fmul",
             "fadds", "fsubs", "fdivs", "fmuls",
             "fmadd", "fmsub", "fnmadd", "fnmsub",
             "fmadds", "fmsubs", "fnmadds", "fnmsubs", "fsel",
             "frsp", "fmr", "fsqrt", "fsqrts", "fres", "frsqrte",
             "fneg", "fabs", "fnabs", "fctiw", "fctiwz", "fctid", "fctidz",
             "fcfid"):
        if record:
            # The record form sets CR1 from FPSCR, not modelled yet.
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"fpscr_record\");",
                    "return;"]
        frt = f"s.fpr[{ops['frt']}]"
        if m in ("fsqrt", "fsqrts", "fres", "frsqrte"):
            # fres/frsqrte are hardware estimates; the model
            # computes the exact value rounded, a documented
            # divergence inside the estimate error bound.
            src = f"s.fpr[{ops['frb']}]"
            if m.startswith("fsqrt"):
                expr = f"std::sqrt({src})"
            elif m == "fres":
                expr = f"1.0 / {src}"
            else:
                expr = f"1.0 / std::sqrt({src})"
            if m in ("fsqrts", "fres"):
                expr = (f"static_cast<double>"
                        f"(static_cast<float>({expr}))")
            return [f"{frt} = {expr};"]
        if m in ("frsp", "fmr", "fneg", "fabs", "fnabs"):
            src = f"s.fpr[{ops['frb']}]"
            expr = {"frsp": f"static_cast<double>(static_cast<float>({src}))",
                    "fmr": src, "fneg": f"-({src})",
                    "fabs": f"std::fabs({src})",
                    "fnabs": f"-std::fabs({src})"}[m]
            return [f"{frt} = {expr};"]
        if m in ("fctiw", "fctiwz", "fctid", "fctidz"):
            wide = "true" if m in ("fctid", "fctidz") else "false"
            trunc = "true" if m.endswith("z") else "false"
            return [f"{frt} = fp_convert_to_int(s.fpr[{ops['frb']}], "
                    f"{wide}, {trunc});"]
        if m == "fcfid":
            return [f"{frt} = fp_convert_from_int(s.fpr[{ops['frb']}]);"]
        single = m.endswith("s")
        if m == "fsel":
            return [f"{frt} = s.fpr[{ops['fra']}] >= 0 ? "
                    f"s.fpr[{ops['frc']}] : s.fpr[{ops['frb']}];"]
        if m.rstrip("s") in ("fmadd", "fmsub", "fnmadd", "fnmsub"):
            a = f"s.fpr[{ops['fra']}]"
            b = f"s.fpr[{ops['frb']}]"
            c = f"s.fpr[{ops['frc']}]"
            if single:
                a, b, c = (f"static_cast<float>({v})" for v in (a, b, c))
            base = m.rstrip("s")
            if base == "fmadd":
                expr = f"std::fma({a}, {c}, {b})"
            elif base == "fmsub":
                expr = f"std::fma({a}, {c}, -({b}))"
            elif base == "fnmadd":
                expr = f"-std::fma({a}, {c}, {b})"
            else:
                expr = f"-std::fma({a}, {c}, -({b}))"
            if single:
                expr = f"static_cast<double>(static_cast<float>({expr}))"
            return [f"{frt} = {expr};"]
        a = f"s.fpr[{ops['fra']}]"
        b = f"s.fpr[{ops['frc'] if m.startswith('fmul') else ops['frb']}]"
        oper = {"fadd": "+", "fsub": "-", "fmul": "*", "fdiv": "/"}[
            m.rstrip("s")]
        if single:
            return [f"{frt} = static_cast<double>("
                    f"static_cast<float>({a}) {oper} "
                    f"static_cast<float>({b}));"]
        return [f"{frt} = {a} {oper} {b};"]

    if m in ("mffs", "mtfsf", "mtfsb0", "mtfsb1", "mtfsfi"):
        if record:
            # The record form sets CR1 from FPSCR, not modelled yet.
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"fpscr_record\");",
                    "return;"]
        if m == "mffs":
            # FPSCR in the low word, high word zero.
            return [f"s.fpr[{ops['frt']}] = std::bit_cast<double>("
                    "std::uint64_t{s.fpscr});"]
        if m == "mtfsf":
            lines = []
            for field in range(8):
                if ops["flm"] & (0x80 >> field):
                    shift = 28 - 4 * field
                    lines.append(
                        f"s.fpscr = (s.fpscr & ~0x{0xF << shift:08x}u) |"
                        f" (static_cast<std::uint32_t>("
                        f"std::bit_cast<std::uint64_t>"
                        f"(s.fpr[{ops['frb']}]))"
                        f" & 0x{0xF << shift:08x}u);")
            return lines or ["// mtfsf with empty mask"]
        if m in ("mtfsb0", "mtfsb1"):
            mask = 1 << (31 - ops["bt"])
            oper = "|" if m == "mtfsb1" else "& ~"
            return [f"s.fpscr = s.fpscr {oper} 0x{mask:08x}u;"]
        shift = 28 - 4 * ops["bf"]
        return [f"s.fpscr = (s.fpscr & ~0x{0xF << shift:08x}u) |"
                f" 0x{ops['imm'] << shift:08x}u;"]

    if m in ("fcmpu", "fcmpo"):
        return [f"s.set_cr_float({ops['bf']}, s.fpr[{ops['fra']}], "
                f"s.fpr[{ops['frb']}]);"]

    if m in ("lvebx", "lvehx", "lvewx", "stvebx", "stvehx",
             "stvewx", "lvsl", "lvsr"):
        # Element access: the low address bits select the element
        # and the access itself is element-aligned; other
        # elements are unchanged. lvsl/lvsr build permute
        # controls from the address offset and touch no memory.
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        vd = ops["vrt"]
        if m in ("lvsl", "lvsr"):
            base = "(ea & 15)" if m == "lvsl" else "(16 - (ea & 15))"
            return [
                "{ std::uint64_t ea = " + ea + ";",
                "  std::uint32_t r[4] = {0, 0, 0, 0};",
                "  for (int i = 0; i < 16; ++i)",
                f"      r[i / 4] |= (({base} + i) & 31u)"
                " << (24 - 8 * (i % 4));",
                "  for (int lane = 0; lane < 4; ++lane)",
                f"      s.vr[{vd}][lane] = r[lane]; }}",
            ]
        size = {"b": 1, "h": 2, "w": 4}[m[3] if m[0] == "l" else m[4]]
        if m.startswith("lv"):
            return [
                "{ std::uint64_t ea = " + ea + ";",
                f"  auto v = guest_load(memory, ea & ~{size - 1}ULL,"
                f" {size});",
                "  if (!v) {",
                f"      s.trap(0x{instr.address:x}, "
                f"0x{instr.word:08x}); return; }}",
                f"  std::uint64_t at = (ea & 15) / {size};",
                f"  std::uint64_t shift = ({4 // size - 1} - at %"
                f" {4 // size}) * {8 * size};",
                f"  std::uint32_t mask = 0x{(1 << (8 * size)) - 1:x}u"
                " << shift;",
                f"  s.vr[{vd}][at / {4 // size}] =",
                f"      (s.vr[{vd}][at / {4 // size}] & ~mask) |",
                "      (static_cast<std::uint32_t>(*v) << shift); }",
            ]
        return [
            "{ std::uint64_t ea = " + ea + ";",
            f"  std::uint64_t at = (ea & 15) / {size};",
            f"  std::uint64_t shift = ({4 // size - 1} - at %"
            f" {4 // size}) * {8 * size};",
            f"  std::uint32_t value = (s.vr[{vd}][at / {4 // size}]"
            " >> shift) & "
            f"0x{(1 << (8 * size)) - 1:x}u;",
            f"  if (!guest_store(memory, ea & ~{size - 1}ULL,"
            f" value, {size})) {{",
            f"      s.trap(0x{instr.address:x}, "
            f"0x{instr.word:08x}); return; }} }}",
        ]

    if m in ("lvlx", "lvlxl", "lvrx", "lvrxl",
             "stvlx", "stvlxl", "stvrx", "stvrxl"):
        # Cell partial quadword access. Left forms move bytes
        # EA..quadword end against the leftmost register bytes;
        # right forms move quadword start..EA-1 against the
        # rightmost. The whole range is bounds-checked by the
        # first access failing before any byte moves: loads build
        # a fresh vector, stores check the range first.
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        vd = ops["vrt"]
        if m.startswith("lv"):
            first = "ea" if m.startswith("lvl") else "(ea & ~15ULL)"
            count = "(16 - (ea & 15))" if m.startswith("lvl") \
                else "(ea & 15)"
            dest = "i" if m.startswith("lvl") else "(16 - (ea & 15) + i)"
            return [
                "{ std::uint64_t ea = " + ea + ";",
                "  std::uint32_t r[4] = {0, 0, 0, 0};",
                "  bool ok = true;",
                f"  for (std::uint64_t i = 0; i < {count}; ++i) {{",
                f"      auto v = guest_load(memory, {first} + i, 1);",
                "      if (!v) { ok = false; break; }",
                f"      std::uint64_t at = {dest};",
                "      r[at / 4] |= static_cast<std::uint32_t>(*v)"
                " << (24 - 8 * (at % 4));",
                "  }",
                "  if (!ok) {",
                f"      s.trap(0x{instr.address:x}, "
                f"0x{instr.word:08x}); return; }}",
                f"  for (int lane = 0; lane < 4; ++lane)",
                f"      s.vr[{vd}][lane] = r[lane]; }}",
            ]
        first = "ea" if m.startswith("stvl") else "(ea & ~15ULL)"
        count = "(16 - (ea & 15))" if m.startswith("stvl") \
            else "(ea & 15)"
        src = "i" if m.startswith("stvl") else "(16 - (ea & 15) + i)"
        return [
            "{ std::uint64_t ea = " + ea + ";",
            f"  std::uint64_t count = {count};",
            f"  std::uint64_t first = {first};",
            "  if (count && !guest_load(memory, first + count - 1, 1)) {",
            f"      s.trap(0x{instr.address:x}, "
            f"0x{instr.word:08x}); return; }}",
            "  for (std::uint64_t i = 0; i < count; ++i) {",
            f"      std::uint64_t at = {src};",
            f"      std::uint32_t byte = (s.vr[{vd}][at / 4]"
            " >> (24 - 8 * (at % 4))) & 0xFFu;",
            "      guest_store(memory, first + i, byte, 1);",
            "  } }",
        ]

    if m in ("lvx", "lvxl", "stvx", "stvxl"):
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        if m in ("lvx", "lvxl"):
            return [f"{{ auto v = guest_load_vector(memory, {ea});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  for (int lane = 0; lane < 4; ++lane) "
                    f"s.vr[{ops['vrt']}][lane] = (*v)[lane]; }}"]
        return [f"if (!guest_store_vector(memory, {ea}, "
                f"s.vr[{ops['vrt']}])) {{",
                f"    s.trap(0x{instr.address:x}, 0x{instr.word:08x}); "
                f"return; }}"]

    if m in ("vspltisb", "vspltish", "vspltisw"):
        size = {"vspltisb": 1, "vspltish": 2, "vspltisw": 4}[m]
        elem = ops["sim"] & ((1 << (8 * size)) - 1)
        lane = 0
        for _ in range(4 // size):
            lane = (lane << (8 * size)) | elem
        return [f"for (int lane = 0; lane < 4; ++lane)",
                f"    s.vr[{ops['vrt']}][lane] = 0x{lane:08x}u;"]

    if m in ("vspltb", "vsplth", "vspltw"):
        size = {"vspltb": 1, "vsplth": 2, "vspltw": 4}[m]
        per_lane = 4 // size
        bits = 8 * size
        mask = (1 << bits) - 1
        uim = ops["uim"]
        shift = (per_lane - 1 - uim % per_lane) * bits
        return [
            f"{{ std::uint32_t v = (s.vr[{ops['vrb']}][{uim // per_lane}]"
            f" >> {shift}) & 0x{mask:x}u;",
            "  std::uint32_t lane = v;",
            *[f"  lane |= lane << {bits * k};"
              for k in range(1, per_lane)],
            "  for (int i = 0; i < 4; ++i)",
            f"      s.vr[{ops['vrt']}][i] = lane; }}",
        ]

    if m in ("vcfux", "vcfsx", "vctuxs", "vctsxs"):
        # Scale by a power of two in double, exact, then convert:
        # from-fixed rounds to nearest even as float; to-fixed
        # truncates toward zero, saturates and sets VSCR SAT.
        # NaN converts to zero in this model.
        scale = f"{1 << ops['uim']}.0"
        src = f"s.vr[{ops['vrb']}][lane]"
        if m in ("vcfux", "vcfsx"):
            value = src if m == "vcfux" else \
                f"static_cast<std::int32_t>({src})"
            body = (f"std::bit_cast<std::uint32_t>(static_cast<float>"
                    f"({value} / {scale}))")
            return ["for (int lane = 0; lane < 4; ++lane)",
                    f"    s.vr[{ops['vrt']}][lane] = {body};"]
        lo, hi = ("0.0", "4294967295.0") if m == "vctuxs" else \
            ("-2147483648.0", "2147483647.0")
        return [
            "for (int lane = 0; lane < 4; ++lane) {",
            f"    double scaled = std::bit_cast<float>({src})"
            f" * {scale};",
            "    double value = std::isnan(scaled) ? 0.0",
            "        : std::trunc(scaled);",
            f"    if (value < {lo} || value > {hi})",
            "        s.vscr_sat = true;",
            f"    value = value < {lo} ? {lo}",
            f"        : value > {hi} ? {hi} : value;",
            f"    s.vr[{ops['vrt']}][lane] =",
            "        static_cast<std::uint32_t>(",
            "            static_cast<std::int64_t>(value));",
            "}",
        ]

    if m in ("vsel", "vperm", "vsldoi"):
        # Byte-granular forms over snapshotted sources, so the
        # destination may alias any source.
        lines = ["{"]
        for name, key in (("a", "vra"), ("b", "vrb")):
            reg = ops[key]
            lines.append(
                f"  std::uint32_t {name}[4] = {{s.vr[{reg}][0], "
                f"s.vr[{reg}][1], s.vr[{reg}][2], s.vr[{reg}][3]}};")
        if m != "vsldoi":
            reg = ops["vrc"]
            lines.append(
                f"  std::uint32_t c[4] = {{s.vr[{reg}][0], "
                f"s.vr[{reg}][1], s.vr[{reg}][2], s.vr[{reg}][3]}};")
        lines += [
            "  auto byte = [](const std::uint32_t* v, int i) {",
            "      return (v[i / 4] >> (24 - 8 * (i % 4))) & 0xFFu;",
            "  };",
            "  std::uint32_t r[4] = {0, 0, 0, 0};",
            "  for (int i = 0; i < 16; ++i) {",
        ]
        if m == "vsel":
            lines.append(
                "      std::uint32_t v = (byte(a, i) & ~byte(c, i))"
                " | (byte(b, i) & byte(c, i));")
        elif m == "vperm":
            lines += [
                "      int at = byte(c, i) & 31;",
                "      std::uint32_t v = at < 16 ? byte(a, at)"
                " : byte(b, at - 16);",
            ]
        else:
            lines.append(
                f"      int at = i + {ops['shb']};")
            lines.append(
                "      std::uint32_t v = at < 16 ? byte(a, at)"
                " : byte(b, at - 16);")
        lines += [
            "      r[i / 4] |= (v & 0xFFu) << (24 - 8 * (i % 4));",
            "  }",
            "  for (int lane = 0; lane < 4; ++lane)",
            f"      s.vr[{ops['vrt']}][lane] = r[lane];",
            "}",
        ]
        return lines

    if m in ("vsl", "vsr", "vslo", "vsro"):
        # Whole-vector shifts. The count sits in the last byte of
        # vrb: low three bits for bit shifts, the next four bits
        # for octet shifts, so one splatted count drives both.
        lines = [
            "{",
            f"  std::uint32_t a[4] = {{s.vr[{ops['vra']}][0], "
            f"s.vr[{ops['vra']}][1], s.vr[{ops['vra']}][2], "
            f"s.vr[{ops['vra']}][3]}};",
            f"  std::uint32_t last = s.vr[{ops['vrb']}][3] & 0xFFu;",
            "  std::uint32_t r[4] = {0, 0, 0, 0};",
        ]
        if m in ("vsl", "vsr"):
            lines.append("  unsigned count = last & 7u;")
            lines.append(
                "  auto shifted = vector_shift_bits(a, count, "
                + ("true" if m == "vsl" else "false") + ");")
            lines.append(
                "  for (int lane = 0; lane < 4; ++lane)")
            lines.append("      r[lane] = shifted[lane];")
        else:
            lines.append("  int count = (last >> 3) & 15;")
            lines += [
                "  auto byte = [](const std::uint32_t* v, int i) {",
                "      return (v[i / 4] >> (24 - 8 * (i % 4)))"
                " & 0xFFu;",
                "  };",
                "  for (int i = 0; i < 16; ++i) {",
            ]
            if m == "vslo":
                lines.append(
                    "      std::uint32_t v = i + count < 16"
                    " ? byte(a, i + count) : 0;")
            else:
                lines.append(
                    "      std::uint32_t v = i >= count"
                    " ? byte(a, i - count) : 0;")
            lines += [
                "      r[i / 4] |= v << (24 - 8 * (i % 4));",
                "  }",
            ]
        lines += [
            "  for (int lane = 0; lane < 4; ++lane)",
            f"      s.vr[{ops['vrt']}][lane] = r[lane];",
            "}",
        ]
        return lines

    if m.startswith("vcmp"):
        size = {"b": 1, "h": 2, "w": 4}.get(m[-1], 4)
        if m.endswith("fp"):
            a = "std::bit_cast<float>(x)"
            b = "std::bit_cast<float>(y)"
        elif m[-2] == "s":
            a, b = "xs", "ys"
        else:
            a, b = "x", "y"
        oper = "==" if "equ" in m or m == "vcmpeqfp" else \
            ">=" if "ge" in m else ">"
        body = [f"std::uint32_t v = ({a} {oper} {b})"
                f" ? 0x{(1 << (8 * size)) - 1:x}u : 0;"]
        lines = _vmx_elem(ops, size, body)
        if record:
            vd = ops["vrt"]
            lines += [
                "{ bool all = true, none = true;",
                "  for (int lane = 0; lane < 4; ++lane) {",
                f"      all = all && s.vr[{vd}][lane] == 0xFFFFFFFFu;",
                f"      none = none && s.vr[{vd}][lane] == 0;",
                "  }",
                "  s.cr_bits[6] = (all ? 8u : 0u) | (none ? 2u : 0u);",
                "  s.cr[6] = all ? -1 : none ? 0 : 2; }",
            ]
        return lines

    if m in ("vmrghb", "vmrghh", "vmrghw",
             "vmrglb", "vmrglh", "vmrglw"):
        # Interleave the high or low half of the two sources,
        # alternating vra and vrb elements; snapshot first so a
        # destination aliasing a source still reads old bytes.
        size = {"b": 1, "h": 2, "w": 4}[m[-1]]
        start = 0 if m[4] == "h" else 8
        lines = ["{ std::uint8_t merged[16];",
                 "  for (int i = 0; i < 16; ++i) {",
                 f"      int elem = i / {size}, within = i % {size};",
                 f"      int src = {start} + (elem / 2) * {size}"
                 " + within;",
                 "      std::uint32_t word = (elem % 2 == 0)"
                 f" ? s.vr[{ops['vra']}][src / 4]"
                 f" : s.vr[{ops['vrb']}][src / 4];",
                 "      merged[i] = static_cast<std::uint8_t>"
                 "(word >> (24 - 8 * (src % 4)));",
                 "  }",
                 "  for (int lane = 0; lane < 4; ++lane)",
                 f"      s.vr[{ops['vrt']}][lane] ="
                 " (std::uint32_t(merged[4 * lane]) << 24) |"
                 " (std::uint32_t(merged[4 * lane + 1]) << 16) |"
                 " (std::uint32_t(merged[4 * lane + 2]) << 8) |"
                 " std::uint32_t(merged[4 * lane + 3]);",
                 "}"]
        return lines

    if m in ("vpkuhum", "vpkuwum", "vpkuhus", "vpkuwus",
             "vpkshus", "vpkswus", "vpkshss", "vpkswss", "vpkpx"):
        # Narrow vra into the first half, vrb into the second.
        # Snapshot both sources so aliasing is safe.
        lines = ["{",
                 f"  std::uint32_t a[4] = {{s.vr[{ops['vra']}][0],"
                 f" s.vr[{ops['vra']}][1], s.vr[{ops['vra']}][2],"
                 f" s.vr[{ops['vra']}][3]}};",
                 f"  std::uint32_t b[4] = {{s.vr[{ops['vrb']}][0],"
                 f" s.vr[{ops['vrb']}][1], s.vr[{ops['vrb']}][2],"
                 f" s.vr[{ops['vrb']}][3]}};",
                 "  std::uint32_t r[4] = {0, 0, 0, 0};"]
        if m == "vpkpx":
            lines += [
                "  for (int i = 0; i < 8; ++i) {",
                "      std::uint32_t px = i < 4 ? a[i] : b[i - 4];",
                "      std::uint32_t v = ((px >> 16) & 0x8000u) |"
                " ((px >> 9) & 0x7C00u) | ((px >> 6) & 0x03E0u) |"
                " ((px >> 3) & 0x001Fu);",
                "      r[i / 2] |= v << (16 * (1 - i % 2));",
                "  }"]
        else:
            size = 2 if m[5] == "h" else 4
            bits = 8 * size
            out_bits = bits // 2
            count = 16 // size
            per_lane = 4 // size
            mask = (1 << bits) - 1
            lines.append(f"  for (int i = 0; i < {2 * count}; ++i) {{")
            lines.append(
                f"      std::uint32_t raw = ((i < {count} ?"
                f" a[(i % {count}) / {per_lane}] :"
                f" b[(i % {count}) / {per_lane}])"
                f" >> (({per_lane - 1} - i % {per_lane}) * {bits}))"
                f" & 0x{mask:x}u;")
            if m.endswith("s"):
                if m[4] == "s":
                    lines.append(
                        "      std::int32_t value ="
                        f" static_cast<std::int32_t>(raw << {32 - bits})"
                        f" >> {32 - bits};")
                else:
                    lines.append(
                        "      std::int64_t value = raw;")
                if m[6] == "s":
                    lo, hi = (-(1 << (out_bits - 1)),
                              (1 << (out_bits - 1)) - 1)
                else:
                    lo, hi = 0, (1 << out_bits) - 1
                lines.append(
                    f"      if (value < {lo}) {{ s.vscr_sat = true;"
                    f" value = {lo}; }}")
                lines.append(
                    f"      if (value > {hi}) {{ s.vscr_sat = true;"
                    f" value = {hi}; }}")
                lines.append(
                    "      std::uint32_t v ="
                    " static_cast<std::uint32_t>(value);")
            else:
                lines.append("      std::uint32_t v = raw;")
            out_per_lane = 4 // (size // 2)
            lines.append(
                f"      r[i / {out_per_lane}] |="
                f" (v & 0x{(1 << out_bits) - 1:x}u)"
                f" << (({out_per_lane - 1} - i % {out_per_lane})"
                f" * {out_bits});")
            lines.append("  }")
        lines.append("  for (int lane = 0; lane < 4; ++lane)")
        lines.append(f"      s.vr[{ops['vrt']}][lane] = r[lane];")
        lines.append("}")
        return lines

    if m in ("vmuloub", "vmulouh", "vmulosb", "vmulosh",
             "vmuleub", "vmuleuh", "vmulesb", "vmulesh"):
        # Multiply the even or odd elements; products are twice
        # as wide. Snapshot sources for aliasing.
        size = 1 if m[-1] == "b" else 2
        bits = 8 * size
        start = 1 if m[4] == "o" else 0
        count = 8 // size
        per_lane = 4 // size
        out_per_lane = 4 // (size * 2)
        lines = ["{",
                 f"  std::uint32_t a[4] = {{s.vr[{ops['vra']}][0],"
                 f" s.vr[{ops['vra']}][1], s.vr[{ops['vra']}][2],"
                 f" s.vr[{ops['vra']}][3]}};",
                 f"  std::uint32_t b[4] = {{s.vr[{ops['vrb']}][0],"
                 f" s.vr[{ops['vrb']}][1], s.vr[{ops['vrb']}][2],"
                 f" s.vr[{ops['vrb']}][3]}};",
                 "  std::uint32_t r[4] = {0, 0, 0, 0};",
                 f"  for (int i = 0; i < {count}; ++i) {{",
                 f"      int src = {start} + 2 * i;"]
        for name, arr in (("x", "a"), ("y", "b")):
            lines.append(
                f"      std::uint32_t {name} = ({arr}[src / {per_lane}]"
                f" >> (({per_lane - 1} - src % {per_lane}) * {bits}))"
                f" & 0x{(1 << bits) - 1:x}u;")
            if m[-2] == "s":
                lines.append(
                    f"      std::int32_t {name}s ="
                    f" static_cast<std::int32_t>({name} << {32 - bits})"
                    f" >> {32 - bits};")
        if m[-2] == "s":
            lines.append(
                "      std::uint32_t v = static_cast<std::uint32_t>"
                "(xs * ys);")
        else:
            lines.append("      std::uint32_t v = x * y;")
        lines.append(
            f"      r[i / {out_per_lane}] |="
            f" (v & 0x{(1 << (2 * bits)) - 1:x}u)"
            f" << (({out_per_lane - 1} - i % {out_per_lane})"
            f" * {2 * bits});")
        lines.append("  }")
        lines.append("  for (int lane = 0; lane < 4; ++lane)")
        lines.append(f"      s.vr[{ops['vrt']}][lane] = r[lane];")
        lines.append("}")
        return lines

    if m in ("vmhaddshs", "vmhraddshs", "vmladduhm", "vmsumubm",
             "vmsummbm", "vmsumuhm", "vmsumuhs", "vmsumshm",
             "vmsumshs"):
        # Three-source multiply-add/sum; snapshot all sources.
        lines = ["{"]
        for name, key in (("a", "vra"), ("b", "vrb"), ("c", "vrc")):
            reg = ops[key]
            lines.append(
                f"  std::uint32_t {name}[4] = {{s.vr[{reg}][0],"
                f" s.vr[{reg}][1], s.vr[{reg}][2], s.vr[{reg}][3]}};")
        lines.append("  std::uint32_t r[4] = {0, 0, 0, 0};")
        def elem(arr, size, signed):
            bits = 8 * size
            per_lane = 4 // size
            raw = (f"(({arr}[i / {per_lane}] >>"
                   f" (({per_lane - 1} - i % {per_lane}) * {bits}))"
                   f" & 0x{(1 << bits) - 1:x}u)")
            if signed:
                return (f"(static_cast<std::int32_t>"
                        f"({raw} << {32 - bits}) >> {32 - bits})")
            return f"std::int64_t({raw})"
        if m in ("vmhaddshs", "vmhraddshs", "vmladduhm"):
            lines.append("  for (int i = 0; i < 8; ++i) {")
            if m == "vmladduhm":
                lines.append(
                    f"      std::uint32_t v = {elem('a', 2, False)} *"
                    f" {elem('b', 2, False)} + {elem('c', 2, False)};")
            else:
                round_add = " + 0x4000" if m == "vmhraddshs" else ""
                lines.append(
                    f"      std::int32_t wide = (({elem('a', 2, True)}"
                    f" * {elem('b', 2, True)}{round_add}) >> 15)"
                    f" + {elem('c', 2, True)};")
                lines.append(
                    "      if (wide < -32768) { s.vscr_sat = true;"
                    " wide = -32768; }")
                lines.append(
                    "      if (wide > 32767) { s.vscr_sat = true;"
                    " wide = 32767; }")
                lines.append(
                    "      std::uint32_t v ="
                    " static_cast<std::uint32_t>(wide);")
            lines.append(
                "      r[i / 2] |= (v & 0xFFFFu)"
                " << (16 * (1 - i % 2));")
            lines.append("  }")
        else:
            size = 1 if m in ("vmsumubm", "vmsummbm") else 2
            a_signed = m in ("vmsummbm", "vmsumshm", "vmsumshs")
            b_signed = m in ("vmsumshm", "vmsumshs")
            group = 4 // size
            lines.append("  for (int i = 0; i < 4; ++i) {")
            if m == "vmsumshs":
                lines.append(
                    "      std::int64_t total ="
                    " static_cast<std::int32_t>(c[i]);")
            else:
                lines.append(
                    "      std::int64_t total = c[i];")
            lines.append(f"      for (int j = 0; j < {group}; ++j) {{")
            # element index expression uses i and j
            def elem_at(arr, signed):
                bits = 8 * size
                per_lane = 4 // size
                idx = f"({group} * i + j)"
                raw = (f"(({arr}[{idx} / {per_lane}] >>"
                       f" (({per_lane - 1} - {idx} % {per_lane})"
                       f" * {bits})) & 0x{(1 << bits) - 1:x}u)")
                if signed:
                    return (f"(static_cast<std::int32_t>"
                            f"({raw} << {32 - bits}) >> {32 - bits})")
                return f"std::int64_t({raw})"
            lines.append(
                f"          total += {elem_at('a', a_signed)} *"
                f" {elem_at('b', b_signed)};")
            lines.append("      }")
            if m == "vmsumuhs":
                lines.append(
                    "      if (total > 0xFFFFFFFFLL) {"
                    " s.vscr_sat = true; total = 0xFFFFFFFFLL; }")
            elif m == "vmsumshs":
                lines.append(
                    "      if (total < -2147483648LL) {"
                    " s.vscr_sat = true; total = -2147483648LL; }")
                lines.append(
                    "      if (total > 2147483647LL) {"
                    " s.vscr_sat = true; total = 2147483647LL; }")
            lines.append(
                "      r[i] = static_cast<std::uint32_t>(total);")
            lines.append("  }")
        lines.append("  for (int lane = 0; lane < 4; ++lane)")
        lines.append(f"      s.vr[{ops['vrt']}][lane] = r[lane];")
        lines.append("}")
        return lines

    if m in _VMX_ELEM_OPS:
        size, body = _VMX_ELEM_OPS[m]
        return _vmx_elem(ops, size, body)

    if m in ("vrefp", "vrsqrtefp", "vexptefp", "vlogefp",
             "vrfin", "vrfiz", "vrfip", "vrfim"):
        src = f"std::bit_cast<float>(s.vr[{ops['vrb']}][lane])"
        expr = {"vrefp": f"1.0f / {src}",
                "vrsqrtefp": f"1.0f / std::sqrt({src})",
                "vexptefp": f"std::exp2({src})",
                "vlogefp": f"std::log2({src})",
                "vrfin": f"std::nearbyint({src})",
                "vrfiz": f"std::trunc({src})",
                "vrfip": f"std::ceil({src})",
                "vrfim": f"std::floor({src})"}[m]
        return ["for (int lane = 0; lane < 4; ++lane)",
                f"    s.vr[{ops['vrt']}][lane] ="
                f" std::bit_cast<std::uint32_t>({expr});"]

    if m in ("vmaxfp", "vminfp"):
        # Documented select: vra wins only on a strict compare,
        # so a NaN in vra yields vrb and a NaN in vrb propagates.
        pick = ">" if m == "vmaxfp" else "<"
        vd = f"s.vr[{ops['vrt']}][lane]"
        va = f"s.vr[{ops['vra']}][lane]"
        vb = f"s.vr[{ops['vrb']}][lane]"
        return ["for (int lane = 0; lane < 4; ++lane) {",
                f"    {vd} = std::bit_cast<float>({va}) {pick}"
                f" std::bit_cast<float>({vb}) ? {va} : {vb};",
                "}"]

    if m in ("vaddfp", "vsubfp", "vmaddfp", "vnmsubfp", "vor"):
        vd = f"s.vr[{ops['vrt']}][lane]"
        va = f"s.vr[{ops['vra']}][lane]"
        vb = f"s.vr[{ops['vrb']}][lane]"
        if m == "vor":
            body = f"{vd} = {va} | {vb};"
        else:
            a = f"std::bit_cast<float>({va})"
            b = f"std::bit_cast<float>({vb})"
            if m == "vaddfp":
                expr = f"{a} + {b}"
            elif m == "vsubfp":
                expr = f"{a} - {b}"
            else:
                c = f"std::bit_cast<float>(s.vr[{ops['vrc']}][lane])"
                # vmaddfp rounds once; vnmsubfp is -(a*c - b).
                expr = (f"std::fma({a}, {c}, {b})" if m == "vmaddfp"
                        else f"-std::fma({a}, {c}, -({b}))")
            body = f"{vd} = std::bit_cast<std::uint32_t>({expr});"
        return ["for (int lane = 0; lane < 4; ++lane) {",
                f"    {body}",
                "}"]

    loads = {"lbz": 1, "lhz": 2, "lwz": 4, "ld": 8, "ldu": 8,
             "lwzu": 4, "lbzu": 1, "lhzu": 2, "lha": 2, "lhau": 2}
    stores = {"stb": 1, "sth": 2, "stw": 4, "std": 8, "stdu": 8,
              "stwu": 4, "stbu": 1, "sthu": 2}
    if m in loads or m in stores:
        size = loads.get(m) or stores[m]
        update = m.endswith("u") and m not in ("lwz",)
        ea = _ea(ops, "ds" if m in ("ld", "std", "ldu", "stdu") else "d")
        if update and not ops["ra"]:
            # Update form with ra = 0 is invalid; trap by name.
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"update_ra_zero\");",
                    "return;"]
        base = _gpr(ops["ra"])
        if m in loads:
            lines = [f"{{ auto v = guest_load(memory, {ea}, {size});",
                     f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}",
                     f"  {rt} = *v; }}"]
            if m in ("lha", "lhau"):
                lines[-1] = (f"  {rt} = static_cast<std::uint64_t>("
                             f"static_cast<std::int64_t>("
                             f"static_cast<std::int16_t>(*v))); }}")
        else:
            lines = [f"if (!guest_store(memory, {ea}, {rt}, {size})) {{",
                     f"    s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}"]
        if update:
            # Base moves only after the access succeeded.
            lines.append(f"{base} = {ea};")
        return lines
    if m in ("dcbst", "dcbf", "dcbtst", "dcbt", "dcbi", "icbi",
             "sync", "eieio"):
        # Cache and barrier hints: no architectural state in the
        # model; ordering is the host's single thread.
        return [f"// {m}"]
    if m == "dcbz":
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        return [f"for (int i = 0; i < 128; i += 8)",
                f"    if (!guest_store(memory, ({ea} & ~127ULL) + i, 0, 8)) {{",
                f"        s.trap(0x{instr.address:x}, "
                f"0x{instr.word:08x}); return; }}"]
    if m in ("lwarx", "ldarx", "stwcx", "stdcx"):
        size = 4 if m in ("lwarx", "stwcx") else 8
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        if m in ("lwarx", "ldarx"):
            return [f"{{ auto v = guest_load(memory, {ea}, {size});",
                    f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                    f"0x{instr.word:08x}); return; }}",
                    f"  {rt} = *v;",
                    f"  s.reserve_valid = true;",
                    f"  s.reserve_address = {ea}; }}"]
        return [f"if (s.reserve_valid && s.reserve_address == {ea} &&",
                f"    guest_store(memory, {ea}, {rt}, {size})) {{",
                "    s.cr[0] = 0; s.sync_cr_bits(0);",
                "} else {",
                "    s.cr[0] = 1; s.sync_cr_bits(0);",
                "}",
                "s.reserve_valid = false;"]
    indexed = {"lbzx": (1, False, False), "lbzux": (1, False, True),
               "lhzx": (2, False, False), "lhzux": (2, False, True),
               "lhax": (2, True, False), "lhaux": (2, True, True),
               "lwzx": (4, False, False), "lwzux": (4, False, True),
               "lwax": (4, True, False), "lwaux": (4, True, True),
               "ldx": (8, False, False), "ldux": (8, False, True),
               "stbx": (1, False, False), "stbux": (1, False, True),
               "sthx": (2, False, False), "sthux": (2, False, True),
               "stwx": (4, False, False), "stwux": (4, False, True),
               "stdx": (8, False, False), "stdux": (8, False, True)}
    if m in indexed:
        size, sign_extend, update = indexed[m]
        ea = f"({_src_ra(ops)} + {_gpr(ops['rb'])})"
        if update and not ops["ra"]:
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"update_ra_zero\");",
                    "return;"]
        if m.startswith("l"):
            value = "*v"
            if sign_extend:
                kind = "std::int16_t" if size == 2 else "std::int32_t"
                value = (f"static_cast<std::uint64_t>"
                         f"(static_cast<std::int64_t>"
                         f"(static_cast<{kind}>(*v)))")
            lines = [f"{{ auto v = guest_load(memory, {ea}, {size});",
                     f"  if (!v) {{ s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}",
                     f"  {rt} = {value}; }}"]
        else:
            lines = [f"if (!guest_store(memory, {ea}, {rt}, {size})) {{",
                     f"    s.trap(0x{instr.address:x}, "
                     f"0x{instr.word:08x}); return; }}"]
        if update:
            # Base moves only after the access succeeded. When rt
            # aliases ra the loaded value is overwritten by EA,
            # as documented for the update forms.
            lines.append(f"{_gpr(ops['ra'])} = {ea};")
        return lines

    if m in ("mfcr", "mfocrf"):
        # mfocrf moves one field in place; the other result bits
        # are undefined on hardware and zero in this model.
        fields = range(8) if m == "mfcr" else [
            f for f in range(8) if ops["fxm"] & (0x80 >> f)]
        lines = [f"{rt} = 0;"]
        for f in fields:
            lines.append(
                f"{rt} |= static_cast<std::uint64_t>(s.cr_bits[{f}])"
                f" << {28 - 4 * f};")
        return lines
    if m in ("mtcrf", "mtocrf"):
        lines = []
        for f in range(8):
            if ops["fxm"] & (0x80 >> f):
                lines.append(
                    f"s.cr_bits[{f}] = static_cast<unsigned>({rt} >> "
                    f"{28 - 4 * f}) & 15u;")
                lines.append(
                    f"s.cr[{f}] = s.cr_bits[{f}] == 8 ? -1 : "
                    f"s.cr_bits[{f}] == 4 ? 1 : "
                    f"s.cr_bits[{f}] == 2 ? 0 : 2;")
        return lines or ["// mtcrf with empty mask"]
    if m == "mftb":
        part = "s.time_base" if ops["spr"] == 268 else "(s.time_base >> 32)"
        return [f"{rt} = {part};", "s.time_base += 1;"]
    if m in ("mflr", "mfctr", "mfvrsave"):
        return [f"{rt} = s.{m[2:]};"]
    if m in ("mtlr", "mtctr", "mtvrsave"):
        return [f"s.{m[2:]} = {rt};"]

    if m in ("rldicl", "rldicr", "rldic", "rldimi",
             "rldcl", "rldcr"):
        def mask64(mb, me):
            out = 0
            for bit in range(64):
                inside = mb <= bit <= me if mb <= me \
                    else bit >= mb or bit <= me
                if inside:
                    out |= 1 << (63 - bit)
            return out
        src = _gpr(ops["ra"])
        if m in ("rldcl", "rldcr"):
            sh = f"({_gpr(ops['rb'])} & 63)"
            rot = (f"(({src} << {sh}) | "
                   f"({src} >> ((64 - {sh}) & 63)))")
            # rldcl clears left of mb; rldcr clears right of me.
            mb, me = (ops["mb"], 63) if m == "rldcl" else (0, ops["mb"])
            expr = f"{rot} & 0x{mask64(mb, me):016x}ULL"
            return done([f"{rt} = {expr};"])
        sh = ops["sh"]
        rot = f"(({src} << {sh}) | ({src} >> {(64 - sh) & 63}))"
        if m == "rldicl":
            expr = f"{rot} & 0x{mask64(ops['mb'], 63):016x}ULL"
        elif m == "rldicr":
            # Clear right: mask bits 0..me survive.
            expr = f"{rot} & 0x{mask64(0, ops['mb']):016x}ULL"
        elif m == "rldic":
            expr = f"{rot} & 0x{mask64(ops['mb'], 63 - sh):016x}ULL"
        else:  # rldimi inserts into the destination under the mask
            mask = mask64(ops["mb"], 63 - sh)
            expr = (f"({rt} & ~0x{mask:016x}ULL) | "
                    f"({rot} & 0x{mask:016x}ULL)")
        return done([f"{rt} = {expr};"])

    if m in ("srawi", "sradi"):
        src = _gpr(ops["ra"])
        if m == "srawi":
            expr = (f"static_cast<std::uint64_t>(static_cast<std::int64_t>("
                    f"static_cast<std::int32_t>({src}) >> {ops['sh']}))")
        else:
            expr = (f"static_cast<std::uint64_t>("
                    f"static_cast<std::int64_t>({src}) >> {ops['sh']})")
        return done([f"{rt} = {expr};"])

    if m in ("addic", "subfic"):
        # addic. arrives with m stripped of its dot and record set.
        src = _src_ra(ops)
        terms = [src, f"{ops['si']}ULL"] if m == "addic" else \
            [f"{ops['si']}ULL", f"~{src}", "1"]
        lines = ["{ auto t = add_carry(" + ", ".join(terms) + ");",
                 f"  {rt} = t.value;",
                 "  s.xer_ca = t.carry; }"]
        return done(lines)

    if m in ("addc", "subfc", "adde", "subfe",
             "addze", "subfze", "addme", "subfme"):
        a = _gpr(ops["ra"])
        b = _gpr(ops.get("rb", 0))
        ca = "(s.xer_ca ? 1 : 0)"
        terms = {
            "addc": [a, b], "subfc": [b, f"~{a}", "1"],
            "adde": [a, b, ca], "subfe": [b, f"~{a}", ca],
            "addze": [a, ca], "subfze": [f"~{a}", ca],
            "addme": [a, ca, "~0ULL"],
            "subfme": [f"~{a}", ca, "~0ULL"],
        }[m]
        lines = ["{ auto t = add_carry(" + ", ".join(terms) + ");",
                 f"  {rt} = t.value;",
                 "  s.xer_ca = t.carry; }"]
        return done(lines)

    ra = _gpr(ops["ra"]) if "ra" in ops else "0"
    rb = _gpr(ops.get("rb", 0))
    if m in ("divw", "divwu", "divd", "divdu"):
        # Division by zero, and INT_MIN / -1 for divw, are
        # architecturally undefined. The model traps by name and
        # writes nothing instead of guessing a Cell result.
        if m == "divw":
            bad = (f"static_cast<std::int32_t>({rb}) == 0 || "
                   f"(static_cast<std::int32_t>({ra}) == "
                   f"std::numeric_limits<std::int32_t>::min() && "
                   f"static_cast<std::int32_t>({rb}) == -1)")
            expr = (f"static_cast<std::uint64_t>(static_cast<std::int64_t>("
                    f"static_cast<std::int32_t>({ra}) / "
                    f"static_cast<std::int32_t>({rb})))")
        elif m == "divd":
            bad = (f"static_cast<std::int64_t>({rb}) == 0 || "
                   f"(static_cast<std::int64_t>({ra}) == "
                   f"std::numeric_limits<std::int64_t>::min() && "
                   f"static_cast<std::int64_t>({rb}) == -1)")
            expr = (f"static_cast<std::uint64_t>"
                    f"(static_cast<std::int64_t>({ra}) / "
                    f"static_cast<std::int64_t>({rb}))")
        elif m == "divdu":
            bad = f"{rb} == 0"
            expr = f"{ra} / {rb}"
        else:
            bad = f"static_cast<std::uint32_t>({rb}) == 0"
            expr = (f"static_cast<std::uint32_t>({ra}) / "
                    f"static_cast<std::uint32_t>({rb})")
        lines = [f"if ({bad}) {{",
                 f"    s.trap_named(0x{instr.address:x}, "
                 f"0x{instr.word:08x}, \"{m}_undefined\");",
                 "    return; }",
                 f"{rt} = {expr};"]
        return done(lines)
    x_ops = {
        "add": f"{rt} = {ra} + {rb};",
        "subf": f"{rt} = {rb} - {ra};",
        "neg": f"{rt} = 0 - {ra};",
        "and": f"{rt} = {ra} & {rb};",
        "andc": f"{rt} = {ra} & ~{rb};",
        "orc": f"{rt} = {ra} | ~{rb};",
        "eqv": f"{rt} = ~({ra} ^ {rb});",
        "or": f"{rt} = {ra} | {rb};",
        "xor": f"{rt} = {ra} ^ {rb};",
        "nand": f"{rt} = ~({ra} & {rb});",
        "nor": f"{rt} = ~({ra} | {rb});",
        "mullw": f"{rt} = static_cast<std::uint64_t>("
                 f"static_cast<std::int64_t>(static_cast<std::int32_t>({ra}))"
                 f" * static_cast<std::int32_t>({rb}));",
        # High-word results: the architecture leaves the upper half
        # undefined in 64-bit mode; the model extends deterministically
        # (sign for mulhw, zero for mulhwu), as with mullw above.
        "mulhw": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                 f"(static_cast<std::int64_t>(static_cast<std::int32_t>({ra}))"
                 f" * static_cast<std::int32_t>({rb})) >> 32));",
        "mulld": f"{rt} = {ra} * {rb};",
        "mulhd": f"{rt} = mulhi_s64({ra}, {rb});",
        "mulhdu": f"{rt} = mulhi_u64({ra}, {rb});",
        "mulhwu": f"{rt} = (static_cast<std::uint64_t>("
                  f"static_cast<std::uint32_t>({ra}))"
                  f" * static_cast<std::uint32_t>({rb})) >> 32;",
        "extsb": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                 f"static_cast<std::int8_t>({ra})));",
        "extsh": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                 f"static_cast<std::int16_t>({ra})));",
        "extsw": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                 f"static_cast<std::int32_t>({ra})));",
        "cntlzw": f"{rt} = std::countl_zero("
                  f"static_cast<std::uint32_t>({ra}));",
        "cntlzd": f"{rt} = std::countl_zero({ra});",
        # Register shift counts are the low 7 bits of rb; word
        # forms zero or sign-fill at 32 and above, doubleword
        # forms zero at 64 and above.
        "slw": f"{rt} = ({rb} & 127) < 32 ? static_cast<std::uint32_t>("
               f"{ra} << ({rb} & 31)) : 0;",
        "srw": f"{rt} = ({rb} & 127) < 32 ? static_cast<std::uint32_t>("
               f"{ra}) >> ({rb} & 31) : 0;",
        "sraw": f"{rt} = static_cast<std::uint64_t>(static_cast<std::int64_t>("
                f"static_cast<std::int32_t>({ra}) >> "
                f"(({rb} & 127) < 32 ? ({rb} & 31) : 31)));",
        "sld": f"{rt} = ({rb} & 127) < 64 ? {ra} << ({rb} & 63) : 0;",
        "srd": f"{rt} = ({rb} & 127) < 64 ? {ra} >> ({rb} & 63) : 0;",
    }
    if m in x_ops:
        return done([x_ops[m]])

    if m == "mcrf":
        return [f"s.cr[{ops['bf']}] = s.cr[{ops['bfa']}];",
                f"s.cr_bits[{ops['bf']}] = s.cr_bits[{ops['bfa']}];"]

    if m in ("cror", "crand", "crxor", "crnor", "crnand",
             "crorc", "crandc", "creqv"):
        a = f"s.cr_bit({ops['bi']})"
        b = f"s.cr_bit({ops['bb']})"
        expr = {"cror": f"{a} || {b}", "crand": f"{a} && {b}",
                "crxor": f"{a} != {b}", "crnor": f"!({a} || {b})",
                "crnand": f"!({a} && {b})", "crorc": f"{a} || !{b}",
                "crandc": f"{a} && !{b}", "creqv": f"{a} == {b}"}[m]
        return [f"s.set_cr_bit({ops['bo']}, {expr});"]

    if m in ("b", "bl", "bc"):
        # The target may be negative (below the image base,
        # or absolute); wrap it to the 32-bit guest address.
        target = ops["li"] & 0xFFFFFFFF
        if ops.get("lk"):
            lines.append(f"s.lr = 0x{(instr.address + 4) & 0xFFFFFFFF:x};")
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
            lines.append(f"s.lr = 0x{(instr.address + 4) & 0xFFFFFFFF:x};")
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
        if instr.mnemonic in ("b", "bl", "bc"):
            target = instr.ops["li"] & 0xFFFFFFFF
            if target in block and target not in external:
                targets.add(target)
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
    out += [f"    s.pc = 0x{end & 0xFFFFFFFF:x};", "}"]
    if standalone:
        out += ["", "} // namespace lbp3::guest"]
    out.append("")
    return "\n".join(out)
