"""PowerPC64 (Cell PPU) instruction decoder, big-endian words.

Written from scratch from the public PowerPC instruction formats.
Table-driven so the supported set grows by adding rows, not branches.
An unknown encoding raises UnknownInstruction naming its address and
word; nothing is guessed.
"""
from dataclasses import dataclass, field


class UnknownInstruction(Exception):
    def __init__(self, address, word):
        self.address = address
        self.word = word
        super().__init__(
            f"unknown PPU instruction 0x{word:08x} at 0x{address:08x}")


@dataclass
class Instr:
    mnemonic: str
    address: int
    word: int
    ops: dict = field(default_factory=dict)

    def text(self):
        parts = [self.mnemonic]
        for key in ("rt", "ra", "rb", "frt", "fra", "frb", "frc",
                    "vrt", "vra", "vrb", "vrc",
                    "bf", "bo", "bi", "si", "ui",
                    "d", "ds", "li", "spr", "sh", "mb", "me"):
            if key in self.ops:
                parts.append(f"{key}={self.ops[key]}")
        return " ".join(parts)


def _fields(word):
    return {
        "op": word >> 26,
        "rt": (word >> 21) & 31,
        "ra": (word >> 16) & 31,
        "rb": (word >> 11) & 31,
        "xo": (word >> 1) & 1023,
        "rc": word & 1,
        "si": _sign(word & 0xFFFF, 16),
        "ui": word & 0xFFFF,
        "ds": _sign(word & 0xFFFC, 16),
        "bf": (word >> 23) & 7,
        "bo": (word >> 21) & 31,
        "bi": (word >> 16) & 31,
        "aa": (word >> 1) & 1,
        "lk": word & 1,
    }


def _sign(value, bits):
    return value - (1 << bits) if value >> (bits - 1) else value


# D-form: opcode -> (mnemonic, operand keys). si is signed, ui unsigned.
_D_FORM = {
    7: ("mulli", ("rt", "ra", "si")),
    10: ("cmpli", ("bf", "ra", "ui")),
    11: ("cmpi", ("bf", "ra", "si")),
    14: ("addi", ("rt", "ra", "si")),
    15: ("addis", ("rt", "ra", "si")),
    24: ("ori", ("rt", "ra", "ui")),
    25: ("oris", ("rt", "ra", "ui")),
    26: ("xori", ("rt", "ra", "ui")),
    27: ("xoris", ("rt", "ra", "ui")),
    28: ("andi.", ("rt", "ra", "ui")),
    29: ("andis.", ("rt", "ra", "ui")),
    32: ("lwz", ("rt", "d", "ra")),
    34: ("lbz", ("rt", "d", "ra")),
    36: ("stw", ("rt", "d", "ra")),
    38: ("stb", ("rt", "d", "ra")),
    40: ("lhz", ("rt", "d", "ra")),
    44: ("sth", ("rt", "d", "ra")),
}

# Floating-point D-form: opcode -> mnemonic. The rt field names the
# floating-point register. The update forms (49, 51, 53, 55) are not
# decoded yet and stay unknown below.
_FP_D_FORM = {48: "lfs", 50: "lfd", 52: "stfs", 54: "stfd"}

# Floating-point A-form under opcodes 59 (single) and 63 (double):
# 5-bit xo -> mnemonic base. Fused multiply-add forms are not decoded
# yet and stay unknown below.
_FP_A_FORM = {18: "fdiv", 20: "fsub", 21: "fadd", 25: "fmul"}

# Floating-point X-form under opcode 63: 10-bit xo -> mnemonic.
# FPSCR moves (mffs, mtfsf, mtfsb*) are not decoded yet.
_FP_X_FORM = {
    0: "fcmpu", 12: "frsp", 14: "fctiw", 15: "fctiwz", 32: "fcmpo",
    40: "fneg", 72: "fmr", 264: "fabs",
    814: "fctid", 815: "fctidz", 846: "fcfid",
}

# DS-form: opcode -> mnemonic, displacement is ds.
_DS_FORM = {58: "ld", 62: "std"}

# VMX (AltiVec) core under opcode 4. VX-form: 11-bit xo -> mnemonic.
# VMX has no plain single-precision multiply; vmaddfp is the
# multiply, fused with its add. Integer vector arithmetic, permute
# and select, and the other logical forms are not decoded yet.
_VMX_VX_FORM = {10: "vaddfp", 74: "vsubfp", 1156: "vor"}

# VMX VA-form under opcode 4: 6-bit xo -> mnemonic, with a fourth
# register field. The low six bits partition the opcode-4 space, so
# these are matched before the VX table.
_VMX_VA_FORM = {46: "vmaddfp", 47: "vnmsubfp"}

# VMX load/store under opcode 31: 11-bit xo -> mnemonic. The
# element forms (lvewx and peers) and VSCR moves are not decoded yet.
_VMX_LS_FORM = {103: "lvx", 359: "lvxl", 231: "stvx", 487: "stvxl"}

# X-form under opcode 31: xo -> (mnemonic, operand keys, has_rc).
# The overflow-enable (OE) variants of the multiply/divide forms add
# 512 to xo and stay unknown: XER overflow is not modelled yet.
_X_FORM = {
    0: ("cmp", ("bf", "ra", "rb"), False),
    11: ("mulhwu", ("rt", "ra", "rb"), True),
    75: ("mulhw", ("rt", "ra", "rb"), True),
    459: ("divwu", ("rt", "ra", "rb"), True),
    491: ("divw", ("rt", "ra", "rb"), True),
    23: ("lwzx", ("rt", "ra", "rb"), False),
    24: ("slw", ("rt", "ra", "rb"), True),
    28: ("and", ("rt", "ra", "rb"), True),
    32: ("cmpl", ("bf", "ra", "rb"), False),
    40: ("subf", ("rt", "ra", "rb"), True),
    87: ("lbzx", ("rt", "ra", "rb"), False),
    124: ("nor", ("rt", "ra", "rb"), True),
    151: ("stwx", ("rt", "ra", "rb"), False),
    215: ("stbx", ("rt", "ra", "rb"), False),
    235: ("mullw", ("rt", "ra", "rb"), True),
    266: ("add", ("rt", "ra", "rb"), True),
    316: ("xor", ("rt", "ra", "rb"), True),
    444: ("or", ("rt", "ra", "rb"), True),
    476: ("nand", ("rt", "ra", "rb"), True),
    536: ("srw", ("rt", "ra", "rb"), True),
    792: ("sraw", ("rt", "ra", "rb"), True),
}

# Sign-extension and count forms under opcode 31: xo -> (mnemonic,
# has_rc). The encoding names the source RS and the destination RA,
# and the RB field is reserved zero. extsw has no record form.
_X_EXT_FORM = {
    26: ("cntlzw", True),
    922: ("extsh", True),
    954: ("extsb", True),
    986: ("extsw", False),
}

# XL-form under opcode 19: xo -> mnemonic (bo, bi operands).
_XL_FORM = {16: "bclr", 528: "bcctr"}

_SPR_NAMES = {8: "lr", 9: "ctr"}


def decode(word, address=0):
    f = _fields(word)
    op = f["op"]

    if op in _D_FORM:
        mnemonic, keys = _D_FORM[op]
        ops = {}
        for key in keys:
            ops[key] = f["si"] if key == "d" else f[key]
        # ori/oris/xori/xoris name the destination ra in the encoding;
        # normalize so rt is always the written register.
        if mnemonic in ("ori", "oris", "xori", "xoris", "andi.", "andis."):
            ops["rt"], ops["ra"] = f["ra"], f["rt"]
        if mnemonic in ("cmpi", "cmpli"):
            ops["l"] = (word >> 21) & 1
        if mnemonic == "ori" and word == 0x60000000:
            mnemonic = "nop"
        return Instr(mnemonic, address, word, ops)

    if op == 21:  # rlwinm, M-form
        # The encoding names the source rs and the destination ra;
        # normalize so rt is always the written register. Every
        # sh/mb/me value is a documented form; the neighbouring
        # rotate forms (rlwimi, rlwnm, rld*) stay unknown below.
        mnemonic = "rlwinm." if f["rc"] else "rlwinm"
        return Instr(mnemonic, address, word,
                     {"rt": f["ra"], "ra": f["rt"],
                      "sh": f["rb"], "mb": (word >> 6) & 31,
                      "me": (word >> 1) & 31})

    if op in _FP_D_FORM:
        return Instr(_FP_D_FORM[op], address, word,
                     {"frt": f["rt"], "d": f["si"], "ra": f["ra"]})

    if op in (59, 63):
        xo5 = (word >> 1) & 31
        if xo5 in _FP_A_FORM:
            mnemonic = _FP_A_FORM[xo5] + ("s" if op == 59 else "")
            # fmul reads frc and its frb field is encoded zero; the
            # other forms read frb and their frc field is encoded zero.
            if mnemonic.startswith("fmul"):
                if f["rb"]:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"], "fra": f["ra"],
                       "frc": (word >> 6) & 31}
            else:
                if (word >> 6) & 31:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"], "fra": f["ra"], "frb": f["rb"]}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if op == 63 and f["xo"] in _FP_X_FORM:
            mnemonic = _FP_X_FORM[f["xo"]]
            if mnemonic in ("fcmpu", "fcmpo"):
                if f["rc"]:
                    raise UnknownInstruction(address, word)
                return Instr(mnemonic, address, word,
                             {"bf": f["bf"], "fra": f["ra"],
                              "frb": f["rb"]})
            # The remaining forms read frb only; fra is encoded zero.
            if f["ra"]:
                raise UnknownInstruction(address, word)
            ops = {"frt": f["rt"], "frb": f["rb"]}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)

    if op == 4:  # VMX
        if (word & 63) in _VMX_VA_FORM:
            return Instr(_VMX_VA_FORM[word & 63], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"], "vrc": (word >> 6) & 31})
        if (word & 0x7FF) in _VMX_VX_FORM:
            return Instr(_VMX_VX_FORM[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        raise UnknownInstruction(address, word)

    if op in _DS_FORM:
        if word & 3:
            raise UnknownInstruction(address, word)
        return Instr(_DS_FORM[op], address, word,
                     {"rt": f["rt"], "ds": f["ds"], "ra": f["ra"]})

    if op == 18:  # b / bl
        li = _sign(word & 0x03FFFFFC, 26)
        target = li if f["aa"] else address + li
        return Instr("bl" if f["lk"] else "b", address, word,
                     {"li": target, "aa": f["aa"], "lk": f["lk"]})

    if op == 16:  # bc
        bd = _sign(word & 0xFFFC, 16)
        target = bd if f["aa"] else address + bd
        return Instr("bc", address, word,
                     {"bo": f["bo"], "bi": f["bi"], "li": target,
                      "aa": f["aa"], "lk": f["lk"]})

    if op == 19 and f["xo"] in _XL_FORM:
        mnemonic = _XL_FORM[f["xo"]]
        if mnemonic == "bclr" and f["bo"] == 20 and not f["lk"]:
            mnemonic = "blr"
        return Instr(mnemonic, address, word,
                     {"bo": f["bo"], "bi": f["bi"], "lk": f["lk"]})

    if op == 31:
        if (word & 0x7FF) in _VMX_LS_FORM:
            return Instr(_VMX_LS_FORM[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "ra": f["ra"],
                          "rb": f["rb"]})
        xo = f["xo"]
        if xo in _X_EXT_FORM:
            mnemonic, has_rc = _X_EXT_FORM[xo]
            if f["rb"] or (f["rc"] and not has_rc):
                raise UnknownInstruction(address, word)
            ops = {"rt": f["ra"], "ra": f["rt"]}
            if has_rc and f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if xo in (339, 467):  # mfspr / mtspr, spr field is split
            spr = ((word >> 11) & 31) * 32 + ((word >> 16) & 31)
            if spr not in _SPR_NAMES:
                raise UnknownInstruction(address, word)
            name = ("mf" if xo == 339 else "mt") + _SPR_NAMES[spr]
            return Instr(name, address, word, {"rt": f["rt"], "spr": spr})
        if xo in _X_FORM:
            mnemonic, keys, has_rc = _X_FORM[xo]
            if f["rc"] and not has_rc:
                raise UnknownInstruction(address, word)
            ops = {key: f[key] for key in keys}
            if mnemonic in ("cmp", "cmpl"):
                ops["l"] = (word >> 21) & 1
            if has_rc and f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)

    raise UnknownInstruction(address, word)


def decode_block(words, base_address):
    """Decode a run of words; the first unknown stops with its address."""
    return [decode(word, base_address + 4 * i)
            for i, word in enumerate(words)]
