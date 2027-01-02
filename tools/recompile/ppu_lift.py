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
        # System call: service dispatch is not modelled yet, so the
        # lifted stub traps by name instead of guessing a result.
        return [f"s.trap_named(0x{instr.address:x}, "
                f"0x{instr.word:08x}, \"syscall\");", "return;"]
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
             "frsp", "fmr",
             "fneg", "fabs", "fctiw", "fctiwz", "fctid", "fctidz",
             "fcfid"):
        if record:
            # The record form sets CR1 from FPSCR, not modelled yet.
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"fpscr_record\");",
                    "return;"]
        frt = f"s.fpr[{ops['frt']}]"
        if m in ("frsp", "fmr", "fneg", "fabs"):
            src = f"s.fpr[{ops['frb']}]"
            expr = {"frsp": f"static_cast<double>(static_cast<float>({src}))",
                    "fmr": src, "fneg": f"-({src})",
                    "fabs": f"std::fabs({src})"}[m]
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

    if m in ("fcmpu", "fcmpo"):
        return [f"s.set_cr_float({ops['bf']}, s.fpr[{ops['fra']}], "
                f"s.fpr[{ops['frb']}]);"]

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

    if m == "mfcr":
        return [f"{rt} = 0;",
                "for (int f = 0; f < 8; ++f)",
                f"    {rt} |= static_cast<std::uint64_t>(s.cr_bits[f])"
                " << (28 - 4 * f);"]
    if m == "mtcrf":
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
    if m in ("mflr", "mfctr"):
        return [f"{rt} = s.{m[2:]};"]
    if m in ("mtlr", "mtctr"):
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
            mb, me = (ops["mb"], 63) if m == "rldcl" else (0, ops["mb"])
            expr = f"{rot} & 0x{mask64(mb, me):016x}ULL"
            return done([f"{rt} = {expr};"])
        sh = ops["sh"]
        rot = f"(({src} << {sh}) | ({src} >> {(64 - sh) & 63}))"
        if m == "rldicl":
            expr = f"{rot} & 0x{mask64(ops['mb'], 63):016x}ULL"
        elif m == "rldicr":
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
        lines = ["{ unsigned __int128 t = " + " + ".join(
                     f"static_cast<unsigned __int128>({t})"
                     for t in terms) + ";",
                 f"  {rt} = static_cast<std::uint64_t>(t);",
                 "  s.xer_ca = (t >> 64) != 0; }"]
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
        lines = ["{ unsigned __int128 t = " + " + ".join(
                     f"static_cast<unsigned __int128>({t})"
                     for t in terms) + ";",
                 f"  {rt} = static_cast<std::uint64_t>(t);",
                 "  s.xer_ca = (t >> 64) != 0; }"]
        return done(lines)

    ra = _gpr(ops["ra"]) if "ra" in ops else "0"
    rb = _gpr(ops.get("rb", 0))
    if m in ("divw", "divwu"):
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
