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
    if m == "ilh":
        # Unsigned immediate into every halfword.
        half = ops["imm"] & 0xFFFF
        value = (half << 16) | half
        return _lanes(f"{rt}[lane] = 0x{value:08x}u;")
    if m == "ilhu":
        # Unsigned immediate into the high half of each word.
        value = (ops["imm"] & 0xFFFF) << 16
        return _lanes(f"{rt}[lane] = 0x{value:08x}u;")
    if m == "iohl":
        # OR the unsigned immediate into the low half of rt
        # itself; with ilhu this forms a full 32-bit constant.
        return _lanes(f"{rt}[lane] = {rt}[lane] | "
                      f"0x{ops['imm'] & 0xFFFF:04x}u;")
    if m in ("andbi", "orbi", "xorbi"):
        # The low eight bits of the immediate, in every byte.
        byte = ops["imm"] & 0xFF
        rep = byte * 0x01010101
        oper = {"andbi": "&", "orbi": "|", "xorbi": "^"}[m]
        src = f"{_reg(ops['ra'])}[lane]"
        return _lanes(f"{rt}[lane] = {src} {oper} 0x{rep:08x}u;")
    if m in ("orhi", "andhi", "xorhi"):
        # Immediate sign-extended to 16 bits, applied to each
        # halfword of the source.
        half = ops["imm"] & 0xFFFF
        rep = (half << 16) | half
        oper = {"orhi": "|", "andhi": "&", "xorhi": "^"}[m]
        src = f"{_reg(ops['ra'])}[lane]"
        return _lanes(f"{rt}[lane] = {src} {oper} 0x{rep:08x}u;")
    if m in ("shlh", "roth", "rotmah", "rotmh",
             "shlhi", "rothi", "rotmahi", "rotmhi"):
        # Independent count per halfword. shlh/shlhi use the
        # low five count bits, 16 or more giving zero;
        # roth/rothi rotate by the low four bits; rotmah and
        # rotmahi shift arithmetically right by the two's
        # complement of the low five count bits, 16 or more
        # giving the sign fill; rotmh/rotmhi are the logical
        # twin, 16 or more giving zero.
        a = f"{_reg(ops['ra'])}[lane]"
        def half(shift, count):
            value = f"(({a} >> {shift}) & 0xFFFFu)"
            if m in ("shlh", "shlhi"):
                return (f"((({count} & 31u) < 16u) ? "
                        f"(({value} << ({count} & 31u)) & 0xFFFFu) "
                        f": 0u)")
            if m in ("roth", "rothi"):
                return (f"std::rotr(static_cast<std::uint16_t>"
                        f"({value}), static_cast<int>("
                        f"(-static_cast<int>({count})) & 15))")
            amount = f"((0u - ({count})) & 31u)"
            if m in ("rotmh", "rotmhi"):
                return (f"(({amount} < 16u) ? "
                        f"({value} >> {amount}) : 0u)")
            return (f"(({amount} < 16u) ? std::bit_cast<"
                    f"std::uint32_t>(std::bit_cast<std::int32_t>"
                    f"({value} << 16) >> static_cast<int>"
                    f"(16u + {amount})) & 0xFFFFu : "
                    f"(({value} >> 15) ? 0xFFFFu : 0u))")
        if "rb" in ops:
            b = f"{_reg(ops['rb'])}[lane]"
            hi = half(16, f"({b} >> 16)")
            lo = half(0, f"({b} & 0xFFFFu)")
        else:
            count = f"{ops['imm'] & 0xFFFFFFFF}u"
            hi = half(16, count)
            lo = half(0, count)
        return _lanes(f"{rt}[lane] = (({hi}) << 16) | ({lo});")
    if m in ("andi", "xori"):
        imm = ops["imm"] & 0xFFFFFFFF
        src = f"{_reg(ops['ra'])}[lane]"
        oper = "&" if m == "andi" else "^"
        return _lanes(f"{rt}[lane] = {src} {oper} 0x{imm:08x}u;")
    if m in ("ai", "sfi", "ori"):
        imm = ops["imm"] & 0xFFFFFFFF
        src = f"{_reg(ops['ra'])}[lane]"
        expr = {"ai": f"{src} + 0x{imm:08x}u",
                "sfi": f"0x{imm:08x}u - {src}",
                "ori": f"{src} | 0x{imm:08x}u"}[m]
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("a", "sf", "or", "and", "xor", "nand", "nor",
             "andc", "orc", "eqv"):
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        expr = {"a": f"{a} + {b}", "sf": f"{b} - {a}",
                "or": f"{a} | {b}", "and": f"{a} & {b}",
                "xor": f"{a} ^ {b}", "nand": f"~({a} & {b})",
                "nor": f"~({a} | {b})", "andc": f"{a} & ~{b}",
                "orc": f"{a} | ~{b}", "eqv": f"{a} ^ ~{b}"}[m]
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("addx", "cg", "cgx", "sfx", "bg", "bgx"):
        # Carry/borrow family. The extended forms also read
        # the least-significant bit of the rt input (the
        # remaining rt input bits are reserved); cg and bg
        # write only 0 or 1. Each lane reads its own inputs
        # before the write, so an aliased target is safe.
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        t = f"({rt}[lane] & 1u)"
        wide_a = f"static_cast<std::uint64_t>({a})"
        wide_b = f"static_cast<std::uint64_t>({b})"
        expr = {
            "addx": f"{a} + {b} + {t}",
            "cg": f"(({wide_a} + {wide_b}) >> 32) & 1u",
            "cgx": f"(({wide_a} + {wide_b} + {t}) >> 32) & 1u",
            "sfx": f"{b} - {a} - 1u + {t}",
            "bg": f"({b} >= {a}) ? 1u : 0u",
            "bgx": f"({t} ? ({b} >= {a}) : ({b} > {a}))"
                   f" ? 1u : 0u",
        }[m]
        return _lanes(f"{rt}[lane] = {expr};")
    if m == "selb":
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        c = f"{_reg(ops['rc'])}[lane]"
        return _lanes(f"{rt}[lane] = ({a} & ~{c}) | ({b} & {c});")
    if m in ("mpy", "mpyu", "mpyh", "mpys", "mpyhh", "mpyhha",
             "mpyhhu", "mpyhhau", "mpyi", "mpyui", "mpya"):
        # Every multiply form works on the 16-bit halves of each
        # word lane; the signed forms sign-extend the half first.
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]" if "rb" in ops else None
        lo_a = f"std::bit_cast<std::int32_t>({a} << 16) >> 16"
        lo_b = (f"std::bit_cast<std::int32_t>({b} << 16) >> 16"
                if b else None)
        hi_a = f"std::bit_cast<std::int32_t>({a}) >> 16"
        hi_b = (f"std::bit_cast<std::int32_t>({b}) >> 16"
                if b else None)
        def cast(expr):
            return f"std::bit_cast<std::uint32_t>({expr})"
        if m == "mpy":
            expr = cast(f"({lo_a}) * ({lo_b})")
        elif m == "mpyu":
            expr = f"({a} & 0xFFFFu) * ({b} & 0xFFFFu)"
        elif m == "mpyi":
            expr = cast(f"({lo_a}) * {ops['imm']}")
        elif m == "mpyui":
            expr = f"({a} & 0xFFFFu) * {ops['imm'] & 0xFFFF}u"
        elif m == "mpya":
            c = f"{_reg(ops['rc'])}[lane]"
            expr = f"{cast(f'({lo_a}) * ({lo_b})')} + {c}"
        elif m == "mpyh":
            expr = f"{cast(f'({hi_a}) * ({lo_b})')} << 16"
        elif m == "mpys":
            expr = cast(f"(({lo_a}) * ({lo_b})) >> 16")
        elif m == "mpyhh":
            expr = cast(f"({hi_a}) * ({hi_b})")
        elif m == "mpyhha":
            expr = f"{cast(f'({hi_a}) * ({hi_b})')} + {rt}[lane]"
        elif m == "mpyhhu":
            expr = f"({a} >> 16) * ({b} >> 16)"
        else:  # mpyhhau
            expr = f"({a} >> 16) * ({b} >> 16) + {rt}[lane]"
        return _lanes(f"{rt}[lane] = {expr};")
    if m == "shufb":
        # Each control byte selects a byte of ra (0x00-0x0F) or
        # rb (0x10-0x1F), or a constant: 10xxxxxx is 0x80,
        # 110xxxxx is 0, 111xxxxx is 0xFF. Sources and control
        # are snapshotted first, so an aliased target is safe.
        src = ", ".join(
            [f"{_reg(ops['ra'])}[{i}]" for i in range(4)] +
            [f"{_reg(ops['rb'])}[{i}]" for i in range(4)])
        ctrl = ", ".join(f"{_reg(ops['rc'])}[{i}]" for i in range(4))
        return [
            "{ std::uint32_t src[8] = {" + src + "};",
            "  std::uint32_t ctrl[4] = {" + ctrl + "};",
            "  std::uint32_t out[4] = {0, 0, 0, 0};",
            "  for (int byte = 0; byte < 16; ++byte) {",
            "      std::uint32_t c = (ctrl[byte / 4] >>",
            "          (24 - 8 * (byte % 4))) & 0xFFu;",
            "      std::uint32_t sel;",
            "      if (c & 0x80u) {",
            "          sel = !(c & 0x40u) ? 0x80u :",
            "              ((c & 0x20u) ? 0xFFu : 0u);",
            "      } else {",
            "          int idx = static_cast<int>(c & 0x1Fu);",
            "          sel = (src[idx / 4] >> (24 - 8 * (idx % 4)))",
            "              & 0xFFu;",
            "      }",
            "      out[byte / 4] |= sel << (24 - 8 * (byte % 4));",
            "  }",
            f"  for (int lane = 0; lane < 4; ++lane) "
            f"{rt}[lane] = out[lane]; }}",
        ]
    if m in ("cbd", "cbx", "chd", "chx",
             "cwd", "cwx", "cdd", "cdx"):
        # Generate-controls forms: the base mask selects rb
        # bytes 0x10..0x1F in shufb, and the aligned low four
        # address bits place the insertion controls over it:
        # 0x03 for a byte, 0x02 0x03 for a halfword,
        # 0x00..0x03 for a word, 0x00..0x07 for a doubleword.
        # The address is the preferred slot of ra plus the
        # preferred slot of rb (x-forms) or the signed I7
        # offset (d-forms), read before any write, so an
        # aliased target is safe.
        size = {"b": 1, "h": 2, "w": 4, "d": 8}[m[1]]
        first = 4 - size if size < 8 else 0
        if "rb" in ops:
            address = (f"{_reg(ops['ra'])}[0] + "
                       f"{_reg(ops['rb'])}[0]")
        elif ops["imm"] >= 0:
            address = f"{_reg(ops['ra'])}[0] + {ops['imm']}u"
        else:
            address = f"{_reg(ops['ra'])}[0] - {-ops['imm']}u"
        return [
            f"{{ std::uint32_t pos = ({address}) & "
            f"{16 - size}u;",
            "  std::uint32_t out[4] = {0, 0, 0, 0};",
            "  for (int byte = 0; byte < 16; ++byte) {",
            "      std::uint32_t c = 0x10u +",
            "          static_cast<std::uint32_t>(byte);",
            "      if (static_cast<std::uint32_t>(byte) >= pos &&",
            f"          static_cast<std::uint32_t>(byte) < "
            f"pos + {size}u) {{",
            f"          c = {first}u +",
            "              static_cast<std::uint32_t>(byte) - pos;",
            "      }",
            "      out[byte / 4] |= c << (24 - 8 * (byte % 4));",
            "  }",
            f"  for (int lane = 0; lane < 4; ++lane) "
            f"{rt}[lane] = out[lane]; }}",
        ]
    if m in ("rotqbi", "rotqbii", "rotqmbi", "rotqmbii",
             "shlqbi", "shlqbii"):
        # The whole quadword moves by bits, word element 0 the
        # most significant word. rotqbi rotates left and shlqbi
        # shifts left by the low three count bits; rotqmbi
        # shifts right by the two's complement of the low three
        # count bits. Register counts come from word element 0
        # only. The source is snapshotted and the count read
        # before any write, so an aliased target is safe. A
        # zero count is guarded: shifting a word by 32 would
        # be undefined in the generated C++.
        if m in ("rotqbi", "shlqbi"):
            count = f"({_reg(ops['rb'])}[0] & 7u)"
        elif m == "rotqmbi":
            count = f"((0u - {_reg(ops['rb'])}[0]) & 7u)"
        elif m == "rotqmbii":
            count = f"{(-ops['imm']) & 7}u"
        else:
            count = f"{ops['imm'] & 7}u"
        src = ", ".join(f"{_reg(ops['ra'])}[{i}]" for i in range(4))
        lines = ["{ std::uint32_t src[4] = {" + src + "};",
                 f"  std::uint32_t n = {count};",
                 "  std::uint32_t out[4];"]
        for lane in range(4):
            if m in ("rotqmbi", "rotqmbii"):
                carry = (f"(src[{lane - 1}] << (32u - n))"
                         if lane else "0u")
                expr = f"(src[{lane}] >> n) | {carry}"
            else:
                if lane < 3:
                    carry = f"(src[{lane + 1}] >> (32u - n))"
                elif m in ("rotqbi", "rotqbii"):
                    carry = "(src[0] >> (32u - n))"
                else:
                    carry = "0u"
                expr = f"(src[{lane}] << n) | {carry}"
            lines.append(
                f"  out[{lane}] = n ? ({expr}) : src[{lane}];")
        lines.append(
            f"  for (int lane = 0; lane < 4; ++lane) "
            f"{rt}[lane] = out[lane]; }}")
        return lines
    if m in ("rotqby", "rotqmby", "shlqby",
             "rotqbyi", "rotqmbyi", "shlqbyi"):
        # The whole quadword moves by bytes, byte 0 the most
        # significant byte of word element 0. rotqby rotates
        # left by the low four count bits; rotqmby shifts
        # right by the two's complement of the low five count
        # bits and shlqby shifts left by the low five, sixteen
        # or more giving zero either way. Register counts come
        # from word element 0 only. The source is snapshotted
        # first, so an aliased target or count is safe.
        if m == "rotqby":
            count = f"({_reg(ops['rb'])}[0] & 0xFu)"
        elif m == "rotqbyi":
            count = f"{ops['imm'] & 0xF}u"
        elif m == "rotqmby":
            count = f"((0u - {_reg(ops['rb'])}[0]) & 31u)"
        elif m == "rotqmbyi":
            count = f"{(-ops['imm']) & 31}u"
        elif m == "shlqby":
            count = f"({_reg(ops['rb'])}[0] & 31u)"
        else:
            count = f"{ops['imm'] & 31}u"
        src = ", ".join(f"{_reg(ops['ra'])}[{i}]" for i in range(4))
        if m in ("rotqby", "rotqbyi"):
            pick = ["      int idx = (byte + static_cast<int>(n)) & 15;",
                    "      std::uint32_t sel = (src[idx / 4] >>",
                    "          (24 - 8 * (idx % 4))) & 0xFFu;"]
        elif m in ("rotqmby", "rotqmbyi"):
            pick = ["      int idx = byte - static_cast<int>(n);",
                    "      std::uint32_t sel = (n < 16u && idx >= 0)",
                    "          ? ((src[idx / 4] >> (24 - 8 * (idx % 4)))",
                    "              & 0xFFu) : 0u;"]
        else:
            pick = ["      int idx = byte + static_cast<int>(n);",
                    "      std::uint32_t sel = (n < 16u && idx < 16)",
                    "          ? ((src[idx / 4] >> (24 - 8 * (idx % 4)))",
                    "              & 0xFFu) : 0u;"]
        return [
            "{ std::uint32_t src[4] = {" + src + "};",
            f"  std::uint32_t n = {count};",
            "  std::uint32_t out[4] = {0, 0, 0, 0};",
            "  for (int byte = 0; byte < 16; ++byte) {",
            *pick,
            "      out[byte / 4] |= sel << (24 - 8 * (byte % 4));",
            "  }",
            f"  for (int lane = 0; lane < 4; ++lane) "
            f"{rt}[lane] = out[lane]; }}",
        ]
    if m in ("rotm", "rotma"):
        # Right shift by the two's complement of the low six
        # count bits; 32 or more shifts the whole word away.
        a = f"{_reg(ops['ra'])}[lane]"
        amount = f"((0u - {_reg(ops['rb'])}[lane]) & 63u)"
        if m == "rotm":
            return _lanes(
                f"{rt}[lane] = ({amount} < 32u) "
                f"? ({a} >> {amount}) : 0u;")
        return _lanes(
            f"{rt}[lane] = ({amount} < 32u) ? std::bit_cast<"
            f"std::uint32_t>(std::bit_cast<std::int32_t>({a}) >> "
            f"static_cast<int>({amount})) : "
            f"(({a} >> 31) ? 0xFFFFFFFFu : 0u);")
    if m in ("rotmi", "rotmai"):
        a = f"{_reg(ops['ra'])}[lane]"
        amount = (-ops["imm"]) & 63
        if amount >= 32:
            if m == "rotmi":
                return _lanes(f"{rt}[lane] = 0u;")
            return _lanes(
                f"{rt}[lane] = ({a} >> 31) ? 0xFFFFFFFFu : 0u;")
        if m == "rotmi":
            return _lanes(f"{rt}[lane] = {a} >> {amount}u;")
        return _lanes(
            f"{rt}[lane] = std::bit_cast<std::uint32_t>("
            f"std::bit_cast<std::int32_t>({a}) >> {amount});")
    if m in ("shl", "rot"):
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        if m == "rot":
            # Rotate count is the low five bits of each lane.
            return _lanes(
                f"{rt}[lane] = std::rotl({a}, "
                f"static_cast<int>({b} & 31u));")
        # Shift count is the low six bits; 32 or more gives zero.
        return _lanes(
            f"{rt}[lane] = (({b} & 63u) < 32u) "
            f"? ({a} << ({b} & 63u)) : 0u;")
    if m in ("shli", "roti"):
        a = f"{_reg(ops['ra'])}[lane]"
        if m == "roti":
            return _lanes(
                f"{rt}[lane] = std::rotl({a}, {ops['imm'] & 31});")
        if ops["imm"] >= 32:
            return _lanes(f"{rt}[lane] = 0u;")
        return _lanes(f"{rt}[lane] = {a} << {ops['imm']}u;")
    if m in ("ceq", "cgt", "clgt"):
        # cgt compares signed words; clgt compares the same
        # bits as unsigned.
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        cond = {"ceq": f"{a} == {b}", "clgt": f"{a} > {b}"}.get(m) or (
            f"std::bit_cast<std::int32_t>({a}) > "
            f"std::bit_cast<std::int32_t>({b})")
        return _lanes(f"{rt}[lane] = ({cond}) ? 0xFFFFFFFFu : 0u;")
    if m in ("ceqb", "cgtb", "clgtb",
             "ceqbi", "cgtbi", "clgtbi"):
        # Each lane holds four independent bytes; results are
        # all-ones or zero per byte. cgtb/cgtbi compare signed
        # bytes, clgtb/clgtbi unsigned. The immediate forms
        # compare against the low eight bits of the signed
        # 10-bit immediate.
        a = f"{_reg(ops['ra'])}[lane]"
        parts = []
        for shift in (24, 16, 8, 0):
            x = f"(({a} >> {shift}) & 0xFFu)"
            if "rb" in ops:
                y = f"(({_reg(ops['rb'])}[lane] >> {shift}) & 0xFFu)"
            else:
                y = f"{ops['imm'] & 0xFF}u"
            if m.startswith("ceq"):
                cond = f"{x} == {y}"
            elif m.startswith("clgt"):
                cond = f"{x} > {y}"
            else:
                cond = (f"(std::bit_cast<std::int32_t>({x} << 24) "
                        f">> 24) > "
                        f"(std::bit_cast<std::int32_t>({y} << 24) "
                        f">> 24)")
            parts.append(f"(({cond}) ? 0xFFu : 0u) << {shift}")
        return _lanes(f"{rt}[lane] = " + " | ".join(parts) + ";")
    if m in ("avgb", "absdb", "sumb"):
        # Byte arithmetic, operands unsigned. avgb averages
        # each byte pair as (ra + rb + 1) >> 1 with no loss
        # of precision; absdb is the absolute byte difference;
        # sumb sums the four bytes of each word into
        # halfwords, the rb sum in the left halfword and the
        # ra sum in the right. Each lane reads only its own
        # sources before writing, so aliasing is safe.
        a = f"{_reg(ops['ra'])}[lane]"
        b = f"{_reg(ops['rb'])}[lane]"
        if m == "sumb":
            def byte_sum(x):
                return " + ".join(
                    f"(({x} >> {shift}) & 0xFFu)"
                    for shift in (24, 16, 8, 0))
            expr = f"(({byte_sum(b)}) << 16) | ({byte_sum(a)})"
        else:
            parts = []
            for shift in (24, 16, 8, 0):
                x = f"(({a} >> {shift}) & 0xFFu)"
                y = f"(({b} >> {shift}) & 0xFFu)"
                if m == "avgb":
                    part = f"(({x} + {y} + 1u) >> 1)"
                else:
                    part = f"({x} > {y} ? {x} - {y} : {y} - {x})"
                parts.append(f"({part} << {shift})")
            expr = " | ".join(parts)
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("ah", "sfh", "ahi", "sfhi",
             "ceqh", "cgth", "ceqhi", "cgthi",
             "clgth", "clgthi"):
        # Each lane holds two independent 16-bit halfwords;
        # results wrap modulo 2^16 with no carry between
        # halves, and compare results are all-ones or zero
        # per half. cgth/cgthi compare signed halfwords;
        # clgth/clgthi compare the same bits as unsigned, the
        # immediate sign-extended to 16 bits first.
        a = f"{_reg(ops['ra'])}[lane]"
        a_hi, a_lo = f"({a} >> 16)", f"({a} & 0xFFFFu)"
        if "rb" in ops:
            b = f"{_reg(ops['rb'])}[lane]"
            b_hi, b_lo = f"({b} >> 16)", f"({b} & 0xFFFFu)"
        imm = ops.get("imm", 0)
        def join(hi, lo):
            return f"((({hi}) & 0xFFFFu) << 16) | (({lo}) & 0xFFFFu)"
        def s16(x):
            return (f"(std::bit_cast<std::int32_t>(({x}) << 16) "
                    f">> 16)")
        if m == "ah":
            expr = join(f"{a_hi} + {b_hi}", f"{a_lo} + {b_lo}")
        elif m == "sfh":
            expr = join(f"{b_hi} - {a_hi}", f"{b_lo} - {a_lo}")
        elif m == "ahi":
            expr = join(f"{a_hi} + {imm & 0xFFFF}u",
                        f"{a_lo} + {imm & 0xFFFF}u")
        elif m == "sfhi":
            expr = join(f"{imm & 0xFFFF}u - {a_hi}",
                        f"{imm & 0xFFFF}u - {a_lo}")
        elif m == "ceqh":
            expr = join(f"{a_hi} == {b_hi} ? 0xFFFFu : 0u",
                        f"{a_lo} == {b_lo} ? 0xFFFFu : 0u")
        elif m == "cgth":
            expr = join(f"{s16(a_hi)} > {s16(b_hi)} "
                        f"? 0xFFFFu : 0u",
                        f"{s16(a_lo)} > {s16(b_lo)} "
                        f"? 0xFFFFu : 0u")
        elif m == "ceqhi":
            expr = join(f"{a_hi} == {imm & 0xFFFF}u "
                        f"? 0xFFFFu : 0u",
                        f"{a_lo} == {imm & 0xFFFF}u "
                        f"? 0xFFFFu : 0u")
        elif m == "cgthi":
            expr = join(f"{s16(a_hi)} > {imm} ? 0xFFFFu : 0u",
                        f"{s16(a_lo)} > {imm} ? 0xFFFFu : 0u")
        elif m == "clgth":
            expr = join(f"{a_hi} > {b_hi} ? 0xFFFFu : 0u",
                        f"{a_lo} > {b_lo} ? 0xFFFFu : 0u")
        else:  # clgthi
            expr = join(f"{a_hi} > {imm & 0xFFFF}u "
                        f"? 0xFFFFu : 0u",
                        f"{a_lo} > {imm & 0xFFFF}u "
                        f"? 0xFFFFu : 0u")
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("ceqi", "cgti", "clgti"):
        # clgti compares unsigned against the sign-extended
        # immediate.
        a = f"{_reg(ops['ra'])}[lane]"
        imm = ops["imm"] & 0xFFFFFFFF
        cond = {"ceqi": f"{a} == 0x{imm:08x}u",
                "clgti": f"{a} > 0x{imm:08x}u"}.get(m) or (
            f"std::bit_cast<std::int32_t>({a}) > {ops['imm']}")
        return _lanes(f"{rt}[lane] = ({cond}) ? 0xFFFFFFFFu : 0u;")
    if m == "fsmbi":
        # Each immediate bit expands to a byte, left to right;
        # the mask is known here, so lanes are constants.
        lanes = []
        for lane in range(4):
            value = 0
            for k in range(4):
                if ops["imm"] >> (15 - 4 * lane - k) & 1:
                    value |= 0xFF << (24 - 8 * k)
            lanes.append(value)
        return [f"{rt}[{lane}] = 0x{lanes[lane]:08x}u;"
                for lane in range(4)]
    if m in ("fsm", "fsmh", "fsmb"):
        # Rightmost bits of the preferred slot expand left to
        # right: 4 bits to words, 8 to halfwords, 16 to bytes.
        # The source is captured first, so aliasing is safe.
        count, width = {"fsm": (4, 32), "fsmh": (8, 16),
                        "fsmb": (16, 8)}[m]
        lines = [f"{{ std::uint32_t mask = "
                 f"{_reg(ops['ra'])}[0] & 0x{(1 << count) - 1:x}u;"]
        for lane in range(4):
            parts = []
            per = 32 // width
            for k in range(per):
                j = lane * per + k
                shift = 24 - 8 * k if width == 8 else \
                    16 - 16 * k if width == 16 else 0
                fill = (1 << width) - 1
                parts.append(
                    f"(((mask >> {count - 1 - j}) & 1u) ? "
                    f"0x{fill << shift:08x}u : 0u)")
            lines.append(f"  {rt}[{lane}] = " +
                         " | ".join(parts) + ";")
        lines.append("}")
        return lines
    if m in ("gb", "gbh", "gbb"):
        # Rightmost bit of each element gathers into the
        # preferred slot, element 0 most significant; every
        # other bit is zero. The inverse of fsm generation.
        # The source is captured first, so aliasing is safe.
        width = {"gb": 32, "gbh": 16, "gbb": 8}[m]
        src = _reg(ops["ra"])
        lines = ["{ std::uint32_t gathered = 0;"]
        for lane in range(4):
            lines.append(f"  std::uint32_t src{lane} = "
                         f"{src}[{lane}];")
        for lane in range(4):
            for k in range(32 // width):
                shift = 32 - width * (k + 1)
                lines.append(
                    f"  gathered = (gathered << 1) | "
                    f"((src{lane} >> {shift}) & 1u);")
        lines.append(f"  {rt}[0] = gathered;")
        for lane in range(1, 4):
            lines.append(f"  {rt}[{lane}] = 0u;")
        lines.append("}")
        return lines
    if m == "clz":
        # Leading zeros per word; a zero word gives 32.
        a = f"{_reg(ops['ra'])}[lane]"
        return _lanes(
            f"{rt}[lane] = static_cast<std::uint32_t>("
            f"std::countl_zero({a}));")
    if m == "cntb":
        # Ones per byte, each count in its own byte.
        a = f"{_reg(ops['ra'])}[lane]"
        parts = [f"(static_cast<std::uint32_t>(std::popcount("
                 f"({a} >> {shift}) & 0xFFu)) << {shift})"
                 for shift in (24, 16, 8, 0)]
        return _lanes(f"{rt}[lane] = " + " | ".join(parts) + ";")
    if m == "xsbh":
        # Sign-extend the low byte of each halfword to 16 bits;
        # the high byte of each half is overwritten by the sign.
        a = f"{_reg(ops['ra'])}[lane]"
        def ext(shift):
            return (f"std::bit_cast<std::uint32_t>("
                    f"std::bit_cast<std::int32_t>(({a} >> {shift}) "
                    f"<< 24) >> 24) & 0xFFFFu")
        return _lanes(
            f"{rt}[lane] = (({ext(16)}) << 16) | ({ext(0)});")
    if m == "xshw":
        # Sign-extend the low halfword of each word to 32 bits.
        a = f"{_reg(ops['ra'])}[lane]"
        return _lanes(
            f"{rt}[lane] = std::bit_cast<std::uint32_t>("
            f"std::bit_cast<std::int32_t>({a} << 16) >> 16);")
    if m == "xswd":
        # Sign-extend the low word of each doubleword to 64
        # bits: the left word becomes all sign bits. Sources
        # are read before either write, so aliasing is safe.
        src = _reg(ops["ra"])
        return [
            f"{{ std::uint32_t lo0 = {src}[1], lo1 = {src}[3];",
            f"  {rt}[0] = (lo0 >> 31) ? 0xFFFFFFFFu : 0u;",
            f"  {rt}[1] = lo0;",
            f"  {rt}[2] = (lo1 >> 31) ? 0xFFFFFFFFu : 0u;",
            f"  {rt}[3] = lo1; }}",
        ]
    if m in ("fma", "fms", "fnms"):
        # Fused: the multiplication is exact and rounded once,
        # as documented. Sign flips keep that exactness for the
        # subtract forms. Host float arithmetic, as with
        # fa/fs/fm: SPU saturation and flush behaviour are not
        # modelled yet and exact Cell results are not claimed.
        a = f"std::bit_cast<float>({_reg(ops['ra'])}[lane])"
        b = f"std::bit_cast<float>({_reg(ops['rb'])}[lane])"
        c = f"std::bit_cast<float>({_reg(ops['rc'])}[lane])"
        expr = {"fma": f"std::fma({a}, {b}, {c})",
                "fms": f"std::fma({a}, {b}, -({c}))",
                "fnms": f"std::fma(-({a}), {b}, {c})"}[m]
        return _lanes(f"{rt}[lane] = std::bit_cast<std::uint32_t>("
                      f"{expr});")
    if m in ("dfa", "dfs", "dfm", "dfma", "dfms", "dfnms",
             "dfnma"):
        # Two doubleword slots: word elements 0-1 and 2-3, the
        # even element the high word. The fused forms also read
        # rt as the addend; every source is captured before
        # either write, so aliasing is safe. Their multiplication
        # is exact and rounded once, as documented; dfnms and
        # dfnma negate the rounded dfms/dfma result, except that
        # a QNaN result has sign bit zero. Host double; FPSCR
        # exception flags are not modelled.
        def slot(reg_no, index):
            reg = _reg(reg_no)
            return (f"std::bit_cast<double>("
                    f"(static_cast<std::uint64_t>({reg}[{2 * index}])"
                    f" << 32) | {reg}[{2 * index + 1}])")
        lines = ["{"]
        for index in range(2):
            a, b = slot(ops["ra"], index), slot(ops["rb"], index)
            c = slot(ops["rt"], index)
            expr = {"dfa": f"{a} + {b}", "dfs": f"{a} - {b}",
                    "dfm": f"{a} * {b}",
                    "dfma": f"std::fma({a}, {b}, {c})",
                    "dfms": f"std::fma({a}, {b}, -({c}))",
                    "dfnms": f"-(std::fma({a}, {b}, -({c})))",
                    "dfnma": f"-(std::fma({a}, {b}, {c}))"}[m]
            if m in ("dfnms", "dfnma"):
                lines.append(f"  double v{index} = {expr};")
                lines.append(
                    f"  if (std::isnan(v{index})) "
                    f"v{index} = std::fabs(v{index});")
                expr = f"v{index}"
            lines.append(f"  std::uint64_t d{index} = "
                         f"std::bit_cast<std::uint64_t>({expr});")
        for index in range(2):
            lines.append(f"  {rt}[{2 * index}] = "
                         f"static_cast<std::uint32_t>(d{index} >> 32);")
            lines.append(f"  {rt}[{2 * index + 1}] = "
                         f"static_cast<std::uint32_t>(d{index});")
        lines.append("}")
        return lines
    if m in ("dfceq", "dfcmeq", "dfcgt", "dfcmgt",
             "frds", "fesd"):
        # Two doubleword slots, as with dfa. Compares produce
        # all-ones or zero per doubleword; two zeros compare
        # equal and never greater, NaN compares false, and the
        # magnitude forms compare absolute values, as documented.
        # frds rounds each double to single in the left word
        # slot and zeroes the right; fesd extends the single in
        # the left word slot and ignores the right. Host
        # double/float with round-to-nearest-even, the FPSCR
        # default; FPSCR rounding modes and exception flags are
        # not modelled, and denormal inputs are not forced to
        # zero. Sources are captured before either write, so
        # aliasing is safe.
        def slot(reg_no, index):
            reg = _reg(reg_no)
            return (f"std::bit_cast<double>("
                    f"(static_cast<std::uint64_t>({reg}[{2 * index}])"
                    f" << 32) | {reg}[{2 * index + 1}])")
        lines = ["{"]
        for index in range(2):
            if m in ("dfceq", "dfcmeq", "dfcgt", "dfcmgt"):
                a = slot(ops["ra"], index)
                b = slot(ops["rb"], index)
                if m in ("dfcmeq", "dfcmgt"):
                    a, b = f"std::fabs({a})", f"std::fabs({b})"
                oper = "==" if m in ("dfceq", "dfcmeq") else ">"
                lines.append(
                    f"  std::uint32_t d{index} = ({a} {oper} {b}) "
                    f"? 0xFFFFFFFFu : 0u;")
            elif m == "frds":
                lines.append(
                    f"  std::uint32_t d{index} = "
                    f"std::bit_cast<std::uint32_t>(static_cast<float>("
                    f"{slot(ops['ra'], index)}));")
            else:
                src = _reg(ops["ra"])
                lines.append(
                    f"  std::uint64_t d{index} = "
                    f"std::bit_cast<std::uint64_t>(static_cast<double>("
                    f"std::bit_cast<float>({src}[{2 * index}])));")
        for index in range(2):
            if m == "fesd":
                lines.append(f"  {rt}[{2 * index}] = "
                             f"static_cast<std::uint32_t>"
                             f"(d{index} >> 32);")
                lines.append(f"  {rt}[{2 * index + 1}] = "
                             f"static_cast<std::uint32_t>(d{index});")
            elif m == "frds":
                lines.append(f"  {rt}[{2 * index}] = d{index};")
                lines.append(f"  {rt}[{2 * index + 1}] = 0;")
            else:
                lines.append(f"  {rt}[{2 * index}] = d{index};")
                lines.append(f"  {rt}[{2 * index + 1}] = d{index};")
        lines.append("}")
        return lines
    if m in ("fa", "fs", "fm"):
        # Host float arithmetic. SPU single precision has an
        # extended exponent range and flush behaviour that are
        # not modelled yet; exact Cell results are not claimed.
        a = f"std::bit_cast<float>({_reg(ops['ra'])}[lane])"
        b = f"std::bit_cast<float>({_reg(ops['rb'])}[lane])"
        oper = {"fa": "+", "fs": "-", "fm": "*"}[m]
        return _lanes(f"{rt}[lane] = std::bit_cast<std::uint32_t>("
                      f"{a} {oper} {b});")
    if m in ("fceq", "fcmeq", "fcgt", "fcmgt"):
        # All-ones or zero per lane. Host float comparison, as
        # with fa/fs/fm: two zeros compare equal and never
        # greater, NaN compares false, and the magnitude forms
        # compare absolute values, as documented.
        a = f"std::bit_cast<float>({_reg(ops['ra'])}[lane])"
        b = f"std::bit_cast<float>({_reg(ops['rb'])}[lane])"
        if m in ("fcmeq", "fcmgt"):
            a, b = f"std::fabs({a})", f"std::fabs({b})"
        oper = "==" if m in ("fceq", "fcmeq") else ">"
        return _lanes(f"{rt}[lane] = ({a} {oper} {b}) "
                      f"? 0xFFFFFFFFu : 0u;")
    if m in ("csflt", "cuflt", "cflts", "cfltu"):
        # Scale is documented valid from 0 to 127; outside that
        # the result is undefined, so trap by name and write
        # nothing instead of guessing.
        scale = ops["imm"]
        if not 0 <= scale <= 127:
            return [f"s.trap_named(0x{instr.address:x}, "
                    f"0x{instr.word:08x}, \"scale_undefined\");",
                    "return;"]
        a = f"{_reg(ops['ra'])}[lane]"
        if m in ("csflt", "cuflt"):
            # Exact in double, scaled exactly, rounded once to
            # float. Host float, as with fa/fs/fm.
            src = (f"std::bit_cast<std::int32_t>({a})"
                   if m == "csflt" else a)
            return _lanes(
                f"{rt}[lane] = std::bit_cast<std::uint32_t>("
                f"static_cast<float>(std::ldexp("
                f"static_cast<double>({src}), {-scale})));")
        # Multiply by 2**scale exactly in double, truncate
        # toward zero, saturate to the documented range. NaN is
        # guarded to zero: its documented result is unproven and
        # a host cast would be undefined behaviour.
        product = (f"std::ldexp(static_cast<double>("
                   f"std::bit_cast<float>({a})), {scale})")
        if m == "cflts":
            expr = (f"(std::isnan({product}) ? 0u : "
                    f"{product} > 2147483647.0 ? 0x7FFFFFFFu : "
                    f"{product} < -2147483648.0 ? 0x80000000u : "
                    f"std::bit_cast<std::uint32_t>("
                    f"static_cast<std::int32_t>({product})))")
        else:
            expr = (f"(std::isnan({product}) || {product} < 0.0 "
                    f"? 0u : {product} > 4294967295.0 "
                    f"? 0xFFFFFFFFu : static_cast<std::uint32_t>("
                    f"{product}))")
        return _lanes(f"{rt}[lane] = {expr};")
    if m in ("frest", "frsqest", "fi"):
        # Documented base/step format: sign, biased exponent,
        # 13-bit base fraction, 10-bit step fraction; fi
        # computes sign * (1.base - 0.000step * Y) scaled by
        # the exponent, Y the low 19 bits of ra as a fraction.
        # Estimates are approximations by design and exact
        # Cell table results are not claimed: the estimate
        # packs a zero step and rounds the base to 13 fraction
        # bits, so where the true reciprocal or reciprocal
        # square root is in the normal range the relative
        # error of the estimate and of the following fi is at
        # most 2**-14. A zero-exponent input gives the maximum
        # sfp magnitude, as in the documented divide-by-zero
        # sequence; a result below 2**-126 flushes to signed
        # zero. fi evaluates the documented equation exactly
        # in integer arithmetic, rounding to nearest even.
        # Each lane reads its inputs before the write, so an
        # aliased target is safe.
        a = f"{_reg(ops['ra'])}[lane]"
        if m == "fi":
            b = f"{_reg(ops['rb'])}[lane]"
            return [
                "for (int lane = 0; lane < 4; ++lane) {",
                f"    std::uint32_t a = {a};",
                f"    std::uint32_t b = {b};",
                "    std::uint64_t n = "
                "(static_cast<std::uint64_t>("
                "8192u + ((b >> 10) & 0x1FFFu)) << 19) - "
                "static_cast<std::uint64_t>(b & 0x3FFu) * "
                "(a & 0x7FFFFu);",
                "    std::uint32_t sign = b & 0x80000000u;",
                "    if (n == 0) {",
                f"        {rt}[lane] = sign;",
                "        continue;",
                "    }",
                "    int shift = 63 - std::countl_zero(n);",
                "    int field = shift + "
                "static_cast<int>((b >> 23) & 0xFFu) - 32;",
                "    if (field < 1) {",
                f"        {rt}[lane] = sign;",
                "        continue;",
                "    }",
                "    std::uint64_t frac = n;",
                "    if (shift > 23) {",
                "        int drop = shift - 23;",
                "        std::uint64_t kept = n >> drop;",
                "        std::uint64_t rest = n - (kept << drop);",
                "        std::uint64_t half = "
                "std::uint64_t{1} << (drop - 1);",
                "        if (rest > half || "
                "(rest == half && (kept & 1u))) {",
                "            ++kept;",
                "        }",
                "        frac = kept;",
                "    } else {",
                "        frac = n << (23 - shift);",
                "    }",
                "    if (frac == (std::uint64_t{1} << 24)) {",
                "        frac >>= 1;",
                "        ++field;",
                "    }",
                f"    {rt}[lane] = sign | "
                "(static_cast<std::uint32_t>(field) << 23) | "
                "static_cast<std::uint32_t>(frac & 0x7FFFFFu);",
                "}",
            ]
        sign_expr = f"({a} & 0x80000000u)" if m == "frest" else "0u"
        target = ("1.0 / x" if m == "frest"
                  else "1.0 / std::sqrt(x)")
        return [
            "for (int lane = 0; lane < 4; ++lane) {",
            f"    std::uint32_t a = {a};",
            f"    std::uint32_t sign = {sign_expr};",
            "    std::uint32_t exp = (a >> 23) & 0xFFu;",
            "    if (exp == 0) {",
            f"        {rt}[lane] = sign | 0x7FFFFFFFu;",
            "        continue;",
            "    }",
            "    double x = std::ldexp(1.0 + "
            "static_cast<double>(a & 0x7FFFFFu) / 8388608.0, "
            "static_cast<int>(exp) - 127);",
            f"    double t = {target};",
            "    if (t < std::ldexp(1.0, -126)) {",
            f"        {rt}[lane] = sign;",
            "        continue;",
            "    }",
            "    int e2 = 0;",
            "    double mantissa = std::frexp(t, &e2);",
            "    int field = e2 - 1 + 127;",
            "    long base = std::lround("
            "(2.0 * mantissa - 1.0) * 8192.0);",
            "    if (base == 8192) {",
            "        base = 0;",
            "        ++field;",
            "    }",
            f"    {rt}[lane] = sign | "
            "(static_cast<std::uint32_t>(field) << 23) | "
            "(static_cast<std::uint32_t>(base) << 10);",
            "}",
        ]
    if m in ("lqd", "stqd", "lqx", "stqx",
             "lqa", "stqa", "lqr", "stqr"):
        # Every form forces the low four address bits to zero
        # and bounds-checks the whole quadword in the helpers,
        # so a failed access changes nothing.
        if m in ("lqd", "stqd"):
            ea = f"({_reg(ops['ra'])}[0] + {ops['disp']})"
        elif m in ("lqx", "stqx"):
            ea = (f"({_reg(ops['ra'])}[0] + "
                  f"{_reg(ops['rb'])}[0])")
        elif m in ("lqa", "stqa"):
            ea = f"0x{ops['disp'] & 0xFFFFFFFF:08x}u"
        else:
            ea = f"0x{ops['target'] & 0xFFFFFFFF:08x}u"
        if m.startswith("l"):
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
        target = ops["target"] & 0xFFFFFFFF
        lines = []
        if m in ("brsl", "brasl"):
            lines += [f"{rt}[0] = 0x{(instr.address + 4) & 0xFFFFFFFF:x}u;",
                      f"{rt}[1] = {rt}[2] = {rt}[3] = 0;"]
        lines.append(f"goto L_{target:x};" if target in targets
                     else f"s.pc = 0x{target:x}u; return;")
        return lines
    if m in ("brz", "brnz", "brhz", "brhnz"):
        # brz/brnz test word element 0 (the preferred slot);
        # brhz/brhnz test halfword element 1, the low half of
        # that word. The condition is read before either path
        # runs, so overwriting the register on a path is safe.
        target = ops["target"] & 0xFFFFFFFF
        tested = (f"{rt}[0]" if m in ("brz", "brnz")
                  else f"({rt}[0] & 0xFFFFu)")
        cond = (f"{tested} == 0" if m in ("brz", "brhz")
                else f"{tested} != 0")
        jump = (f"goto L_{target:x};" if target in targets
                else f"s.pc = 0x{target:x}u; return;")
        return [f"if ({cond}) {{ {jump} }}"]
    if m in ("bi", "bisl"):
        # The target is read before the link write, so a bisl
        # whose link register is also the source still branches
        # to the address it held.
        lines = [f"{{ std::uint32_t target = {_reg(ops['ra'])}[0] & ~3u;"]
        if m == "bisl":
            lines += [f"  {rt}[0] = 0x{(instr.address + 4) & 0xFFFFFFFF:x}u;",
                      f"  {rt}[1] = {rt}[2] = {rt}[3] = 0;"]
        # An indirect target inside the block resumes there, so
        # call and return work within one lifted chunk; anything
        # else sets pc and returns for the caller to dispatch.
        lines.append("  switch (target) {")
        for address in sorted(block):
            lines.append(f"  case 0x{address & 0xFFFFFFFF:x}u: "
                         f"goto L_{address:x};")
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
        if instr.mnemonic in ("br", "bra", "brsl", "brasl",
                              "brz", "brnz", "brhz", "brhnz"):
            target = instr.ops["target"] & 0xFFFFFFFF
            if target in block:
                targets.add(target)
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
            "#include <cmath>",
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
    out += [f"    s.pc = 0x{end & 0xFFFFFFFF:x}u;", "}"]
    if standalone:
        out += ["", "} // namespace lbp3::spu"]
    out.append("")
    return "\n".join(out)
