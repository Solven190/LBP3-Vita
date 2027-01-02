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
    8: ("subfic", ("rt", "ra", "si")),
    12: ("addic", ("rt", "ra", "si")),
    13: ("addic.", ("rt", "ra", "si")),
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
    33: ("lwzu", ("rt", "d", "ra")),
    35: ("lbzu", ("rt", "d", "ra")),
    37: ("stwu", ("rt", "d", "ra")),
    39: ("stbu", ("rt", "d", "ra")),
    41: ("lhzu", ("rt", "d", "ra")),
    42: ("lha", ("rt", "d", "ra")),
    43: ("lhau", ("rt", "d", "ra")),
    45: ("sthu", ("rt", "d", "ra")),
}

# Floating-point D-form: opcode -> mnemonic. The rt field names the
# floating-point register. The update forms (49, 51, 53, 55) are not
# decoded yet and stay unknown below.
_FP_D_FORM = {48: "lfs", 50: "lfd", 52: "stfs", 54: "stfd"}

# Floating-point A-form under opcodes 59 (single) and 63 (double):
# 5-bit xo -> mnemonic base. Fused multiply-add forms are not decoded
# yet and stay unknown below.
_FP_A_FORM = {18: "fdiv", 20: "fsub", 21: "fadd", 22: "fsqrt",
              24: "fres", 25: "fmul", 26: "frsqrte",
              28: "fmsub", 29: "fmadd", 30: "fnmsub", 31: "fnmadd", 23: "fsel"}

# Floating-point X-form under opcode 63: 10-bit xo -> mnemonic.
_FP_X_FORM = {
    0: "fcmpu", 12: "frsp", 14: "fctiw", 15: "fctiwz", 32: "fcmpo",
    40: "fneg", 72: "fmr", 136: "fnabs", 264: "fabs",
    814: "fctid", 815: "fctidz", 846: "fcfid",
}

# DS-form: opcode -> {xo: mnemonic}, displacement is ds. The low
# two bits select the form; lwa (58 xo 2) is not decoded yet.
_DS_FORM = {58: {0: "ld", 1: "ldu"}, 62: {0: "std", 1: "stdu"}}

# Rotate-double forms under opcode 30. MD-form xo (bits 27..29):
# rldicl/rldicr/rldic/rldimi, shift six bits split across the word,
# mask begin/end six bits. MDS-form xo (bits 27..30): rldcl/rldcr,
# shift from rb. Source is rs, destination ra; normalised below.
_MD_FORM = {0: "rldicl", 1: "rldicr", 2: "rldic", 3: "rldimi"}
_MDS_FORM = {8: "rldcl", 9: "rldcr"}

# Carry/borrow family under opcode 31: xo -> mnemonic. These read
# and write XER CA; the OE variants (+512) stay unknown.
_CARRY_FORM = {10: "addc", 8: "subfc", 138: "adde", 136: "subfe",
               202: "addze", 200: "subfze", 234: "addme",
               232: "subfme"}

# VMX (AltiVec) core under opcode 4. VX-form: 11-bit xo -> mnemonic.
# VMX has no plain single-precision multiply; vmaddfp is the
# multiply, fused with its add. Integer families are added in the
# order real code stops discovery on them; the rest stay unknown.
_VMX_VX_FORM = {10: "vaddfp", 74: "vsubfp", 1156: "vor",
                1034: "vmaxfp", 1098: "vminfp"}

# VMX splat-immediate under opcode 4: signed 5-bit sim in the vra
# field, vrb field encoded zero.
_VMX_SPLAT_IMM = {780: "vspltisb", 844: "vspltish", 908: "vspltisw"}

# VMX splat from a register element: uim index in the vra field
# (4, 3 or 2 bits by element size, high bits zero), source vrb.
_VMX_SPLAT_REG = {524: ("vspltb", 15), 588: ("vsplth", 7),
                  652: ("vspltw", 3)}

# VMX fixed/float conversion: 5-bit scale uim in the vra field,
# source vrb. To-fixed forms saturate and set VSCR SAT.
_VMX_CONVERT = {778: "vcfux", 842: "vcfsx", 906: "vctuxs",
                970: "vctsxs"}

# VMX compares, VC form: 10-bit xo, Rc in bit 10 of the xo field
# sets CR6 (all true / all false). vcmpbfp stays unknown.
_VMX_VC_FORM = {6: "vcmpequb", 70: "vcmpequh", 134: "vcmpequw",
                518: "vcmpgtub", 582: "vcmpgtuh", 646: "vcmpgtuw",
                774: "vcmpgtsb", 838: "vcmpgtsh", 902: "vcmpgtsw",
                198: "vcmpeqfp", 454: "vcmpgefp", 710: "vcmpgtfp"}

# VMX unary float estimate/round: source vrb, vra encoded zero.
# Estimates are modelled exact in the lifter, a documented
# divergence inside the hardware estimate bound.
_VMX_UNARY_FP = {266: "vrefp", 330: "vrsqrtefp", 394: "vexptefp",
                 458: "vlogefp", 522: "vrfin", 586: "vrfiz",
                 650: "vrfip", 714: "vrfim"}

# VMX elementwise integer families: xo -> mnemonic. Element size
# and signedness live in the lifter's table beside the semantics.
_VMX_ELEM = {0: "vaddubm", 64: "vadduhm", 128: "vadduwm",
             384: "vaddcuw", 512: "vaddubs", 576: "vadduhs",
             640: "vadduws", 768: "vaddsbs", 832: "vaddshs",
             896: "vaddsws", 1024: "vsububm", 1088: "vsubuhm",
             1152: "vsubuwm", 1408: "vsubcuw", 1536: "vsububs",
             1600: "vsubuhs", 1664: "vsubuws", 1792: "vsubsbs",
             1856: "vsubshs", 1920: "vsubsws",
             2: "vmaxub", 66: "vmaxuh", 130: "vmaxuw",
             258: "vmaxsb", 322: "vmaxsh", 386: "vmaxsw",
             514: "vminub", 578: "vminuh", 642: "vminuw",
             770: "vminsb", 834: "vminsh", 898: "vminsw",
             1028: "vand", 1092: "vandc", 1220: "vxor",
             1284: "vnor",
             4: "vrlb", 68: "vrlh", 132: "vrlw",
             260: "vslb", 324: "vslh", 388: "vslw", 452: "vsl",
             516: "vsrb", 580: "vsrh", 644: "vsrw", 708: "vsr",
             772: "vsrab", 836: "vsrah", 900: "vsraw",
             1036: "vslo", 1100: "vsro"}

# VMX merge: interleave the high or low half of vra and vrb
# element by element (bytes, halfwords or words).
_VMX_MERGE = {12: "vmrghb", 76: "vmrghh", 140: "vmrghw",
              268: "vmrglb", 332: "vmrglh", 396: "vmrglw"}

# VMX pack: narrow vra into the first half of the result and
# vrb into the second, modulo or saturate; vpkpx packs pixels.
_VMX_PACK = {14: "vpkuhum", 78: "vpkuwum", 142: "vpkuhus",
             206: "vpkuwus", 270: "vpkshus", 334: "vpkswus",
             398: "vpkshss", 462: "vpkswss", 782: "vpkpx"}

# VMX multiply even/odd: every second byte or halfword, product
# twice as wide. The word forms are ISA 2.07, not Cell.
_VMX_MUL = {8: "vmuloub", 72: "vmulouh", 264: "vmulosb",
            328: "vmulosh", 520: "vmuleub", 584: "vmuleuh",
            776: "vmulesb", 840: "vmulesh"}

# VMX VA-form under opcode 4: 6-bit xo -> mnemonic, with a fourth
# register field. The low six bits partition the opcode-4 space, so
# these are matched before the VX table. vsldoi carries a 4-bit
# byte shift in the fourth field instead of a register.
_VMX_VA_FORM = {42: "vsel", 43: "vperm", 46: "vmaddfp",
                47: "vnmsubfp", 32: "vmhaddshs",
                33: "vmhraddshs", 34: "vmladduhm",
                36: "vmsumubm", 37: "vmsummbm", 38: "vmsumuhm",
                39: "vmsumuhs", 40: "vmsumshm", 41: "vmsumshs"}

# VMX load/store under opcode 31: 10-bit xo -> mnemonic. The
# VSCR moves are not decoded yet.
# lvlx/lvrx/stvlx/stvrx are the Cell left/right partial forms.
_VMX_LS_FORM = {103: "lvx", 359: "lvxl", 231: "stvx", 487: "stvxl",
                519: "lvlx", 775: "lvlxl", 551: "lvrx", 807: "lvrxl",
                647: "stvlx", 903: "stvlxl", 679: "stvrx",
                935: "stvrxl",
                7: "lvebx", 39: "lvehx", 71: "lvewx",
                135: "stvebx", 167: "stvehx", 199: "stvewx",
                6: "lvsl", 38: "lvsr"}

# Floating-point indexed load/store under opcode 31: xo ->
# mnemonic. The rt field names the floating-point register.
_FP_X_LS = {535: "lfsx", 567: "lfsux", 599: "lfdx", 631: "lfdux",
            663: "stfsx", 695: "stfsux", 727: "stfdx",
            759: "stfdux", 983: "stfiwx"}

# X-form under opcode 31: xo -> (mnemonic, operand keys, has_rc).
# The overflow-enable (OE) variants of the multiply/divide forms add
# 512 to xo and stay unknown: XER overflow is not modelled yet.
_X_FORM = {
    0: ("cmp", ("bf", "ra", "rb"), False),
    11: ("mulhwu", ("rt", "ra", "rb"), True),
    75: ("mulhw", ("rt", "ra", "rb"), True),
    459: ("divwu", ("rt", "ra", "rb"), True),
    9: ("mulhdu", ("rt", "ra", "rb"), True),
    73: ("mulhd", ("rt", "ra", "rb"), True),
    233: ("mulld", ("rt", "ra", "rb"), True),
    457: ("divdu", ("rt", "ra", "rb"), True),
    489: ("divd", ("rt", "ra", "rb"), True),
    491: ("divw", ("rt", "ra", "rb"), True),
    23: ("lwzx", ("rt", "ra", "rb"), False),
    21: ("ldx", ("rt", "ra", "rb"), False),
    53: ("ldux", ("rt", "ra", "rb"), False),
    149: ("stdx", ("rt", "ra", "rb"), False),
    181: ("stdux", ("rt", "ra", "rb"), False),
    341: ("lwax", ("rt", "ra", "rb"), False),
    373: ("lwaux", ("rt", "ra", "rb"), False),
    279: ("lhzx", ("rt", "ra", "rb"), False),
    311: ("lhzux", ("rt", "ra", "rb"), False),
    343: ("lhax", ("rt", "ra", "rb"), False),
    375: ("lhaux", ("rt", "ra", "rb"), False),
    407: ("sthx", ("rt", "ra", "rb"), False),
    439: ("sthux", ("rt", "ra", "rb"), False),
    55: ("lwzux", ("rt", "ra", "rb"), False),
    119: ("lbzux", ("rt", "ra", "rb"), False),
    183: ("stwux", ("rt", "ra", "rb"), False),
    247: ("stbux", ("rt", "ra", "rb"), False),
    24: ("slw", ("rt", "ra", "rb"), True),
    28: ("and", ("rt", "ra", "rb"), True),
    60: ("andc", ("ra", "rt", "rb"), True),
    284: ("eqv", ("ra", "rt", "rb"), True),
    412: ("orc", ("ra", "rt", "rb"), True),
    32: ("cmpl", ("bf", "ra", "rb"), False),
    40: ("subf", ("rt", "ra", "rb"), True),
    104: ("neg", ("rt", "ra"), True),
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
    27: ("sld", ("rt", "ra", "rb"), True),
    539: ("srd", ("rt", "ra", "rb"), True),
}

# Sign-extension and count forms under opcode 31: xo -> (mnemonic,
# has_rc). The encoding names the source RS and the destination RA,
# and the RB field is reserved zero. extsw has no record form.
_X_EXT_FORM = {
    26: ("cntlzw", True),
    58: ("cntlzd", True),
    922: ("extsh", True),
    954: ("extsb", True),
    986: ("extsw", False),
}

# XL-form under opcode 19: xo -> mnemonic (bo, bi operands).
_XL_FORM = {16: "bclr", 528: "bcctr"}

# CR logic under opcode 19: xo -> mnemonic, bo/bi/bb bit operands.
_CR_FORM = {449: "cror", 193: "crand", 257: "crxor", 225: "crnor",
            289: "crnand", 417: "crorc", 129: "crandc", 33: "creqv"}

_SPR_NAMES = {8: "lr", 9: "ctr", 256: "vrsave"}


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

    if op == 30:  # rld* rotate double, MD/MDS forms
        xo_md = (word >> 2) & 7
        xo_mds = (word >> 1) & 15
        # Mask field is split: low five bits at 6..10, high bit
        # at bit 5 (not a contiguous six-bit field at 5..10).
        mb = ((word >> 6) & 31) | (((word >> 5) & 1) << 5)
        if xo_mds in _MDS_FORM:
            mnemonic = _MDS_FORM[xo_mds]
            ops = {"rt": f["ra"], "ra": f["rt"], "rb": f["rb"],
                   "mb": mb}
        elif xo_md in _MD_FORM:
            mnemonic = _MD_FORM[xo_md]
            ops = {"rt": f["ra"], "ra": f["rt"],
                   "sh": f["rb"] | (((word >> 1) & 1) << 5),
                   "mb": mb}
        else:
            raise UnknownInstruction(address, word)
        if f["rc"]:
            ops["rc"] = 1
            mnemonic += "."
        return Instr(mnemonic, address, word, ops)

    if op in (20, 23):  # rlwimi / rlwnm, M-form
        mnemonic = "rlwimi" if op == 20 else "rlwnm"
        ops = {"rt": f["ra"], "ra": f["rt"],
               "mb": (word >> 6) & 31, "me": (word >> 1) & 31}
        if op == 20:
            ops["sh"] = f["rb"]
        else:
            ops["rb"] = f["rb"]
        if f["rc"]:
            ops["rc"] = 1
            mnemonic += "."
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
            base = _FP_A_FORM[xo5]
            # fres is single-only and frsqrte double-only; their
            # names carry no s suffix. The rest gain s in single.
            mnemonic = base if base in ("fres", "frsqrte") else \
                base + ("s" if op == 59 else "")
            # fres exists only in single precision, frsqrte only
            # in double; the other opcode is reserved.
            if (mnemonic == "fres" and op != 59) or \
                    (mnemonic == "frsqrte" and op != 63):
                raise UnknownInstruction(address, word)
            # fsqrt/fres/frsqrte read frb only; fra and frc are
            # encoded zero.
            if mnemonic.rstrip("s") in ("fsqrt", "fres", "frsqrte"):
                if f["ra"] or (word >> 6) & 31:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"], "frb": f["rb"]}
                if f["rc"]:
                    ops["rc"] = 1
                    mnemonic += "."
                return Instr(mnemonic, address, word, ops)
            # fmul reads frc and its frb field is encoded zero; the
            # other forms read frb and their frc field is encoded zero.
            if mnemonic.startswith("fmul"):
                if f["rb"]:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"], "fra": f["ra"],
                       "frc": (word >> 6) & 31}
            elif mnemonic.rstrip("s") in ("fmadd", "fmsub",
                                          "fnmadd", "fnmsub", "fsel"):
                ops = {"frt": f["rt"], "fra": f["ra"], "frb": f["rb"],
                       "frc": (word >> 6) & 31}
            else:
                if (word >> 6) & 31:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"], "fra": f["ra"], "frb": f["rb"]}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if op == 63 and f["xo"] in (583, 711, 38, 70, 134):
            # FPSCR moves. mffs: frt, middle fields zero.
            # mtfsf: FLM mask bits 7..14, W bit 15 zero, frb.
            # mtfsb0/1: bit number bt in the rt field.
            # mtfsfi: field bf, immediate bits 16..19.
            xo = f["xo"]
            if xo == 583:
                if f["ra"] or f["rb"]:
                    raise UnknownInstruction(address, word)
                ops = {"frt": f["rt"]}
                mnemonic = "mffs"
            elif xo == 711:
                if (word >> 16) & 1:
                    raise UnknownInstruction(address, word)
                ops = {"flm": (word >> 17) & 255, "frb": f["rb"]}
                mnemonic = "mtfsf"
            elif xo in (38, 70):
                if f["ra"] or f["rb"]:
                    raise UnknownInstruction(address, word)
                ops = {"bt": f["rt"]}
                mnemonic = "mtfsb1" if xo == 38 else "mtfsb0"
            else:
                if (word >> 16) & 127 or (word >> 11) & 1:
                    raise UnknownInstruction(address, word)
                ops = {"bf": f["bf"], "imm": (word >> 12) & 15}
                mnemonic = "mtfsfi"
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
        # VA form partitions the space by its low six bits, so
        # it is matched before every VX table.
        if (word & 63) == 44:  # vsldoi, 4-bit byte shift
            if (word >> 10) & 1:
                raise UnknownInstruction(address, word)
            return Instr("vsldoi", address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"],
                          "shb": (word >> 6) & 15})
        if (word & 63) in _VMX_VA_FORM:
            return Instr(_VMX_VA_FORM[word & 63], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"], "vrc": (word >> 6) & 31})
        if (word & 0x3FF) in _VMX_VC_FORM:
            mnemonic = _VMX_VC_FORM[word & 0x3FF]
            ops = {"vrt": f["rt"], "vra": f["ra"], "vrb": f["rb"]}
            if (word >> 10) & 1:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if (word & 0x7FF) in _VMX_SPLAT_IMM:
            if f["rb"]:
                raise UnknownInstruction(address, word)
            return Instr(_VMX_SPLAT_IMM[word & 0x7FF], address, word,
                         {"vrt": f["rt"],
                          "sim": _sign(f["ra"], 5)})
        if (word & 0x7FF) in _VMX_SPLAT_REG:
            mnemonic, limit = _VMX_SPLAT_REG[word & 0x7FF]
            if f["ra"] > limit:
                raise UnknownInstruction(address, word)
            return Instr(mnemonic, address, word,
                         {"vrt": f["rt"], "vrb": f["rb"],
                          "uim": f["ra"]})
        if (word & 0x7FF) in _VMX_CONVERT:
            return Instr(_VMX_CONVERT[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vrb": f["rb"],
                          "uim": f["ra"]})
        if (word & 0x7FF) in _VMX_UNARY_FP:
            if f["ra"]:
                raise UnknownInstruction(address, word)
            return Instr(_VMX_UNARY_FP[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vrb": f["rb"]})
        if (word & 0x7FF) in _VMX_ELEM:
            return Instr(_VMX_ELEM[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        if (word & 0x7FF) in _VMX_MERGE:
            return Instr(_VMX_MERGE[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        if (word & 0x7FF) in _VMX_PACK:
            return Instr(_VMX_PACK[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        if (word & 0x7FF) in _VMX_MUL:
            return Instr(_VMX_MUL[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        if (word & 0x7FF) in _VMX_VX_FORM:
            return Instr(_VMX_VX_FORM[word & 0x7FF], address, word,
                         {"vrt": f["rt"], "vra": f["ra"],
                          "vrb": f["rb"]})
        raise UnknownInstruction(address, word)

    if op in _DS_FORM:
        mnemonic = _DS_FORM[op].get(word & 3)
        if mnemonic is None:
            raise UnknownInstruction(address, word)
        return Instr(mnemonic, address, word,
                     {"rt": f["rt"], "ds": f["ds"], "ra": f["ra"]})

    if op == 17:  # sc, system call; lev field, reserved bits zero
        if word & 0x03FFFC01 or not word & 2:
            raise UnknownInstruction(address, word)
        return Instr("sc", address, word, {"lev": (word >> 5) & 127})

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

    if op == 19 and f["xo"] == 0:  # mcrf, copy a CR field
        if f["bo"] & 3 or f["bi"] & 3 or (word >> 11) & 31 or f["rc"]:
            raise UnknownInstruction(address, word)
        return Instr("mcrf", address, word,
                     {"bf": f["bo"] >> 2, "bfa": f["bi"] >> 2})
    if op == 19 and f["xo"] in _CR_FORM:
        if f["rc"]:
            raise UnknownInstruction(address, word)
        return Instr(_CR_FORM[f["xo"]], address, word,
                     {"bo": f["bo"], "bi": f["bi"],
                      "bb": (word >> 11) & 31})
    if op == 19 and f["xo"] in _XL_FORM:
        mnemonic = _XL_FORM[f["xo"]]
        if mnemonic == "bclr" and f["bo"] == 20 and not f["lk"]:
            mnemonic = "blr"
        return Instr(mnemonic, address, word,
                     {"bo": f["bo"], "bi": f["bi"], "lk": f["lk"]})

    if op == 31:
        if f["xo"] in _VMX_LS_FORM and not f["rc"]:
            return Instr(_VMX_LS_FORM[f["xo"]], address, word,
                         {"vrt": f["rt"], "ra": f["ra"],
                          "rb": f["rb"]})
        xo = f["xo"]
        if xo in _FP_X_LS:
            if f["rc"]:
                raise UnknownInstruction(address, word)
            return Instr(_FP_X_LS[xo], address, word,
                         {"frt": f["rt"], "ra": f["ra"],
                          "rb": f["rb"]})
        if xo in _X_EXT_FORM:
            mnemonic, has_rc = _X_EXT_FORM[xo]
            if f["rb"] or (f["rc"] and not has_rc):
                raise UnknownInstruction(address, word)
            ops = {"rt": f["ra"], "ra": f["rt"]}
            if has_rc and f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if xo in (19, 144):
            # mfcr/mtcrf, and the one-field mfocrf/mtocrf when
            # bit 11 is set; FXM (bits 12..19) then names exactly
            # one CR field. Bit 20 is reserved zero.
            fxm = (word >> 12) & 255
            one = (word >> 20) & 1
            if f["rc"] or (word >> 11) & 1:
                raise UnknownInstruction(address, word)
            if xo == 19 and not one and fxm:
                raise UnknownInstruction(address, word)
            if one and bin(fxm).count("1") != 1:
                raise UnknownInstruction(address, word)
            mnemonic = {(19, 0): "mfcr", (19, 1): "mfocrf",
                        (144, 0): "mtcrf", (144, 1): "mtocrf"}[(xo, one)]
            return Instr(mnemonic, address, word,
                         {"rt": f["rt"], "fxm": fxm})
        if xo == 371:  # mftb, tbr field split like spr
            tbr = ((word >> 11) & 31) * 32 + ((word >> 16) & 31)
            if tbr not in (268, 269) or f["rc"]:
                raise UnknownInstruction(address, word)
            return Instr("mftb", address, word,
                         {"rt": f["rt"], "spr": tbr})
        if xo in (339, 467):  # mfspr / mtspr, spr field is split
            spr = ((word >> 11) & 31) * 32 + ((word >> 16) & 31)
            if spr not in _SPR_NAMES:
                raise UnknownInstruction(address, word)
            name = ("mf" if xo == 339 else "mt") + _SPR_NAMES[spr]
            return Instr(name, address, word, {"rt": f["rt"], "spr": spr})
        if xo in (54, 86, 246, 278, 470, 982, 1014, 598, 854):
            mnemonic = {54: "dcbst", 86: "dcbf", 246: "dcbtst",
                        278: "dcbt", 470: "dcbi", 982: "icbi",
                        1014: "dcbz", 598: "sync", 854: "eieio"}[xo]
            if f["rc"]:
                raise UnknownInstruction(address, word)
            return Instr(mnemonic, address, word,
                         {"rt": f["rt"], "ra": f["ra"], "rb": f["rb"]})
        if xo in (20, 84, 150, 214):  # lwarx/ldarx/stwcx./stdcx.
            mnemonic = {20: "lwarx", 84: "ldarx",
                        150: "stwcx.", 214: "stdcx."}[xo]
            if xo in (20, 84) and f["rc"]:
                raise UnknownInstruction(address, word)
            return Instr(mnemonic, address, word,
                         {"rt": f["rt"], "ra": f["ra"], "rb": f["rb"]})
        if xo == 824:  # srawi, shift immediate in rb field
            mnemonic = "srawi"
            ops = {"rt": f["ra"], "ra": f["rt"], "sh": f["rb"]}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if (word >> 2) & 511 == 413:  # sradi, 9-bit xo, sh high bit
            mnemonic = "sradi"
            ops = {"rt": f["ra"], "ra": f["rt"],
                   "sh": f["rb"] | (((word >> 1) & 1) << 5)}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if xo in _CARRY_FORM:
            mnemonic = _CARRY_FORM[xo]
            # addze/subfze/addme/subfme read ra only; rb is reserved.
            if mnemonic in ("addze", "subfze", "addme", "subfme") \
                    and f["rb"]:
                raise UnknownInstruction(address, word)
            ops = {"rt": f["rt"], "ra": f["ra"], "rb": f["rb"]}
            if f["rc"]:
                ops["rc"] = 1
                mnemonic += "."
            return Instr(mnemonic, address, word, ops)
        if xo in _X_FORM:
            mnemonic, keys, has_rc = _X_FORM[xo]
            if f["rc"] and not has_rc:
                raise UnknownInstruction(address, word)
            ops = {key: f[key] for key in keys}
            if mnemonic in ("and", "andc", "or", "orc", "xor", "eqv",
                            "nand", "nor", "slw", "srw", "sraw",
                            "sld", "srd"):
                # Logical and register-shift X-forms name the
                # destination in the RA field and the first
                # source in the RS field (or RA,RS,RB), unlike
                # arithmetic forms (add RT,RA,RB). Normalize to
                # rt=destination, ra=first source.
                ops = {"rt": f["ra"], "ra": f["rt"], "rb": f["rb"]}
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
