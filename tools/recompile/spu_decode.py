"""Cell SPU instruction decoder, big-endian words.

Written from scratch from the public SPU instruction formats.
Table-driven by format, like the PPU decoder, so the supported
set grows by adding rows. An unknown encoding raises
UnknownInstruction naming its address and word; nothing is
guessed. The reference decision for ps3recomp (MIT, study only,
no code copied) is in docs/LAYOUT.md.
"""
from dataclasses import dataclass, field


class UnknownInstruction(Exception):
    def __init__(self, address, word):
        self.address = address
        self.word = word
        super().__init__(
            f"unknown SPU instruction 0x{word:08x} at 0x{address:08x}")


@dataclass
class Instr:
    mnemonic: str
    address: int
    word: int
    ops: dict = field(default_factory=dict)

    def text(self):
        parts = [self.mnemonic]
        for key in ("rt", "ra", "rb", "rc", "imm", "disp", "target",
                    "channel"):
            if key in self.ops:
                parts.append(f"{key}={self.ops[key]}")
        return " ".join(parts)


def _sign(value, bits):
    return value - (1 << bits) if value >> (bits - 1) else value


# RR format: 11-bit opcode -> mnemonic.
_RR_FORM = {
    0x00D: "rdch",
    0x00F: "rchcnt",
    0x040: "sf",
    0x041: "or",
    0x042: "bg",
    0x0C2: "cg",
    0x340: "addx",
    0x341: "sfx",
    0x342: "cgx",
    0x343: "bgx",
    0x048: "sfh",
    0x049: "nor",
    0x053: "absdb",
    0x058: "rot",
    0x059: "rotm",
    0x05A: "rotma",
    0x05B: "shl",
    0x05C: "roth",
    0x05D: "rotmh",
    0x05E: "rotmah",
    0x05F: "shlh",
    0x0C0: "a",
    0x0C1: "and",
    0x0C8: "ah",
    0x0D3: "avgb",
    0x0C9: "nand",
    0x240: "cgt",
    0x250: "cgtb",
    0x2C0: "clgt",
    0x2C8: "clgth",
    0x2D0: "clgtb",
    0x241: "xor",
    0x2C1: "andc",
    0x2C9: "orc",
    0x249: "eqv",
    0x253: "sumb",
    0x248: "cgth",
    0x3C0: "ceq",
    0x3C8: "ceqh",
    0x3D0: "ceqb",
    0x3C4: "mpy",
    0x3C5: "mpyh",
    0x3C6: "mpyhh",
    0x3C7: "mpys",
    0x3CC: "mpyu",
    0x3CE: "mpyhhu",
    0x346: "mpyhha",
    0x34E: "mpyhhau",
    0x10D: "wrch",
    0x1A8: "bi",
    0x1C4: "lqx",
    0x144: "stqx",
    0x1A9: "bisl",
    0x2A5: "clz",
    0x2A6: "xswd",
    0x2AE: "xshw",
    0x2B4: "cntb",
    0x2B6: "xsbh",
    0x1B0: "gb",
    0x1B1: "gbh",
    0x1B2: "gbb",
    0x1B4: "fsm",
    0x1B5: "fsmh",
    0x1B6: "fsmb",
    0x1D8: "rotqbi",
    0x1D9: "rotqmbi",
    0x1DB: "shlqbi",
    0x1D4: "cbx",
    0x1D5: "chx",
    0x1D6: "cwx",
    0x1D7: "cdx",
    0x1DC: "rotqby",
    0x1DD: "rotqmby",
    0x1DF: "shlqby",
    0x2C4: "fa",
    0x2C5: "fs",
    0x2C6: "fm",
    0x3C2: "fceq",
    0x3CA: "fcmeq",
    0x2C2: "fcgt",
    0x2CA: "fcmgt",
    0x2CC: "dfa",
    0x2CD: "dfs",
    0x2CE: "dfm",
    0x35C: "dfma",
    0x35D: "dfms",
    0x35E: "dfnms",
    0x35F: "dfnma",
    0x3C3: "dfceq",
    0x3CB: "dfcmeq",
    0x2C3: "dfcgt",
    0x2CB: "dfcmgt",
    0x3B9: "frds",
    0x3B8: "fesd",
    0x1B8: "frest",
    0x1B9: "frsqest",
    0x3D4: "fi",
}

# Convert format: 10-bit opcode, then an I8 scale field. The
# scale is 155 - I8 for integer-to-float and 173 - I8 for
# float-to-integer, documented valid from 0 to 127; the decoder
# reports the scale as imm and the lift traps outside the range.
_CONVERT_FORM = {
    0x1DA: "csflt",
    0x1DB: "cuflt",
    0x1D8: "cflts",
    0x1D9: "cfltu",
}

# RI10 format: 8-bit opcode -> mnemonic. The immediate is signed
# 10-bit; for lqd/stqd it is the s14 displacement divided by 16.
_RI10_FORM = {
    0x04: "ori",
    0x05: "orhi",
    0x15: "andhi",
    0x45: "xorhi",
    0x06: "orbi",
    0x0C: "sfi",
    0x0D: "sfhi",
    0x14: "andi",
    0x16: "andbi",
    0x1C: "ai",
    0x1D: "ahi",
    0x44: "xori",
    0x46: "xorbi",
    0x4C: "cgti",
    0x4D: "cgthi",
    0x4E: "cgtbi",
    0x2C: "clgti",
    0x2D: "clgthi",
    0x2E: "clgtbi",
    0x7C: "ceqi",
    0x7D: "ceqhi",
    0x7E: "ceqbi",
    0x74: "mpyi",
    0x75: "mpyui",
    0x24: "stqd",
    0x34: "lqd",
}

# RI16 format: 9-bit opcode -> mnemonic. Branch immediates are
# signed word offsets from the branch address; il sign-extends
# its immediate, ilhu/ilh/iohl take it unsigned.
_RI16_FORM = {
    0x040: "brz",
    0x042: "brnz",
    0x044: "brhz",
    0x046: "brhnz",
    0x041: "stqa",
    0x047: "stqr",
    0x060: "bra",
    0x061: "lqa",
    0x067: "lqr",
    0x062: "brasl",
    0x064: "br",
    0x065: "fsmbi",
    0x066: "brsl",
    0x081: "il",
    0x082: "ilhu",
    0x083: "ilh",
    0x0C1: "iohl",
}

# RI18 format: 7-bit opcode -> mnemonic.
_RI18_FORM = {0x21: "ila"}

# RI7 format: 11-bit opcode -> mnemonic. The immediate sits in
# the rb field: shli/shlhi take an unsigned count, the rotate
# forms a signed 7-bit count (negative rotates or shifts right),
# and the generate-controls d-forms a signed 7-bit address
# offset added to the preferred slot of ra.
_RI7_FORM = {
    0x078: "roti",
    0x079: "rotmi",
    0x07A: "rotmai",
    0x07B: "shli",
    0x07C: "rothi",
    0x07D: "rotmhi",
    0x07E: "rotmahi",
    0x07F: "shlhi",
    0x1F8: "rotqbii",
    0x1F9: "rotqmbii",
    0x1FB: "shlqbii",
    0x1FC: "rotqbyi",
    0x1FD: "rotqmbyi",
    0x1FF: "shlqbyi",
    0x1F4: "cbd",
    0x1F5: "chd",
    0x1F6: "cwd",
    0x1F7: "cdd",
}

# RRR format: 4-bit opcode -> mnemonic. rc sits above rb.
# mpya and the fused float forms are decoded separately below:
# their fields sit rotated against selb/shufb (rt on top, rc
# at the bottom).
_RRR_FORM = {0x08: "selb", 0x0B: "shufb"}
_RRR_ROTATED_FORM = {0x0C: "mpya", 0x0D: "fnms", 0x0E: "fma",
                     0x0F: "fms"}


def decode(word, address=0):
    rt = word & 0x7F
    ra = (word >> 7) & 0x7F
    rb = (word >> 14) & 0x7F

    op4 = word >> 28
    if op4 in _RRR_ROTATED_FORM:
        return Instr(_RRR_ROTATED_FORM[op4], address, word,
                     {"rt": (word >> 21) & 0x7F, "ra": ra,
                      "rb": rb, "rc": rt})
    if op4 in _RRR_FORM:
        return Instr(_RRR_FORM[op4], address, word,
                     {"rt": rt, "ra": ra, "rb": rb,
                      "rc": (word >> 21) & 0x7F})

    op7 = word >> 25
    if op7 in _RI18_FORM:
        return Instr(_RI18_FORM[op7], address, word,
                     {"rt": rt, "imm": (word >> 7) & 0x3FFFF})

    op9 = word >> 23
    if op9 in _RI16_FORM:
        mnemonic = _RI16_FORM[op9]
        imm = _sign((word >> 7) & 0xFFFF, 16)
        if mnemonic == "il":
            return Instr(mnemonic, address, word,
                         {"rt": rt, "imm": imm})
        if mnemonic in ("lqa", "stqa"):
            # I16 with two zero bits appended, sign-extended:
            # the a-form local-store address itself.
            return Instr(mnemonic, address, word,
                         {"rt": rt, "disp": 4 * imm})
        if mnemonic in ("lqr", "stqr"):
            # The same value added to the instruction address.
            return Instr(mnemonic, address, word,
                         {"rt": rt, "disp": 4 * imm,
                          "target": (address + 4 * imm) & 0xFFFFFFFF})
        if mnemonic in ("ilhu", "ilh", "iohl", "fsmbi"):
            return Instr(mnemonic, address, word,
                         {"rt": rt, "imm": (word >> 7) & 0xFFFF})
        base = address if mnemonic in (
            "br", "brsl", "brz", "brnz", "brhz", "brhnz") else 0
        return Instr(mnemonic, address, word,
                     {"rt": rt, "target": (base + 4 * imm) & 0xFFFFFFFF})

    op10 = word >> 22
    if op10 in _CONVERT_FORM:
        mnemonic = _CONVERT_FORM[op10]
        i8 = (word >> 14) & 0xFF
        base = 155 if mnemonic in ("csflt", "cuflt") else 173
        return Instr(mnemonic, address, word,
                     {"rt": rt, "ra": ra, "imm": base - i8})

    op8 = word >> 24
    if op8 in _RI10_FORM:
        mnemonic = _RI10_FORM[op8]
        imm = _sign((word >> 14) & 0x3FF, 10)
        if mnemonic in ("lqd", "stqd"):
            return Instr(mnemonic, address, word,
                         {"rt": rt, "ra": ra, "disp": 16 * imm})
        return Instr(mnemonic, address, word,
                     {"rt": rt, "ra": ra, "imm": imm})

    op11 = word >> 21
    if op11 in _RI7_FORM:
        mnemonic = _RI7_FORM[op11]
        if mnemonic in ("rotqbii", "shlqbii"):
            # Documented u3 count in the low immediate bits.
            imm = rb & 7
        elif mnemonic == "rotqmbii":
            # Documented s3 count in the low immediate bits.
            imm = _sign(rb & 7, 3)
        else:
            imm = rb & 0x3F if mnemonic in (
                "shli", "shlhi", "shlqbyi") else _sign(rb, 7)
        return Instr(mnemonic, address, word,
                     {"rt": rt, "ra": ra, "imm": imm})
    if op11 == 0x001:
        return Instr("lnop", address, word, {})
    if op11 in _RR_FORM:
        mnemonic = _RR_FORM[op11]
        if mnemonic in ("bi", "bisl", "clz", "cntb",
                        "xsbh", "xshw", "xswd",
                        "fsm", "fsmh", "fsmb",
                        "gb", "gbh", "gbb",
                        "frds", "fesd", "frest", "frsqest"):
            # Single-source forms; the rb field is unused.
            return Instr(mnemonic, address, word,
                         {"rt": rt, "ra": ra})
        if mnemonic in ("rdch", "rchcnt", "wrch"):
            # The channel number sits in the ra field; the bits
            # between opcode and channel are ignored, as
            # documented. wrch reads rt, the others write it.
            return Instr(mnemonic, address, word,
                         {"rt": rt, "channel": ra})
        return Instr(mnemonic, address, word,
                     {"rt": rt, "ra": ra, "rb": rb})

    raise UnknownInstruction(address, word)


def decode_block(words, base_address):
    """Decode a run of words; the first unknown stops with its address."""
    return [decode(word, base_address + 4 * i)
            for i, word in enumerate(words)]
