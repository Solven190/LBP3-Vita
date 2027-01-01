#!/usr/bin/env python3
"""Analyze a decrypted PS3 executable (ELF64 PowerPC, big-endian).

Read-only and key-free: this parses the standard ELF header, program
headers, section headers, dynamic entries and symbol tables. A signed
or encrypted SELF container is recognised by its magic and reported as
such; nothing here decrypts it or invents its contents.
"""

import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prx

ELF_MAGIC = b"\x7fELF"
SELF_MAGIC = b"SCE\x00"
ELFCLASS64 = 2
ELFDATA2MSB = 2
EM_PPC64 = 21
EHDR_SIZE = 64
PHDR_SIZE = 56
SHDR_SIZE = 64
DYN_SIZE = 16
SYM_SIZE = 24

PT_NAMES = {
    0: "PT_NULL", 1: "PT_LOAD", 2: "PT_DYNAMIC", 3: "PT_INTERP",
    4: "PT_NOTE", 6: "PT_PHDR", 7: "PT_TLS",
    0x6474E550: "PT_GNU_EH_FRAME", 0x6474E551: "PT_GNU_STACK",
    0x6474E552: "PT_GNU_RELRO",
    0x60000001: "PT_PROC_PARAM", 0x60000002: "PT_PROC_PRX_PARAM",
    0x700000A4: "PT_SCE_PPURELA",
}
SHT_NAMES = {
    0: "SHT_NULL", 1: "SHT_PROGBITS", 2: "SHT_SYMTAB", 3: "SHT_STRTAB",
    4: "SHT_RELA", 5: "SHT_HASH", 6: "SHT_DYNAMIC", 7: "SHT_NOTE",
    8: "SHT_NOBITS", 9: "SHT_REL", 11: "SHT_DYNSYM", 14: "SHT_INIT_ARRAY",
    15: "SHT_FINI_ARRAY", 16: "SHT_PREINIT_ARRAY",
    0x700000A4: "SHT_SCE_PPURELA",
    0x6FFFFFF6: "SHT_GNU_HASH", 0x6FFFFFFD: "SHT_VERDEF",
    0x6FFFFFFE: "SHT_VERNEED", 0x6FFFFFFF: "SHT_VERSYM",
}
ET_NAMES = {0: "ET_NONE", 1: "ET_REL", 2: "ET_EXEC", 3: "ET_DYN", 4: "ET_CORE",
            0xFFA4: "ET_SCE_PPURELEXEC"}
DT_NAMES = {
    0: "DT_NULL", 1: "DT_NEEDED", 2: "DT_PLTRELSZ", 3: "DT_PLTGOT",
    4: "DT_HASH", 5: "DT_STRTAB", 6: "DT_SYMTAB", 7: "DT_RELA",
    8: "DT_RELASZ", 9: "DT_RELAENT", 10: "DT_STRSZ", 11: "DT_SYMENT",
    12: "DT_INIT", 13: "DT_FINI", 14: "DT_SONAME", 15: "DT_RPATH",
    17: "DT_REL", 18: "DT_RELSZ", 19: "DT_RELENT", 20: "DT_PLTREL",
    21: "DT_DEBUG", 22: "DT_TEXTREL", 23: "DT_JMPREL",
    24: "DT_BIND_NOW", 25: "DT_INIT_ARRAY", 26: "DT_FINI_ARRAY",
    27: "DT_INIT_ARRAYSZ", 28: "DT_FINI_ARRAYSZ", 29: "DT_RUNPATH",
    30: "DT_FLAGS", 32: "DT_PREINIT_ARRAY", 33: "DT_PREINIT_ARRAYSZ",
    0x6FFFFEF5: "DT_GNU_HASH", 0x6FFFFFF0: "DT_VERSYM",
    0x6FFFFFFC: "DT_VERDEF", 0x6FFFFFFD: "DT_VERDEFNUM",
    0x6FFFFFFE: "DT_VERNEED", 0x6FFFFFFF: "DT_VERNEEDNUM",
    0x6FFFFFFB: "DT_FLAGS_1",
}
STB_NAMES = {0: "LOCAL", 1: "GLOBAL", 2: "WEAK"}
STT_NAMES = {0: "NOTYPE", 1: "OBJECT", 2: "FUNC", 3: "SECTION",
             4: "FILE", 5: "COMMON", 6: "TLS"}


def classify(data):
    """Name an executable from its first bytes, without decrypting."""
    if not data:
        return "empty"
    if data[:4] == SELF_MAGIC:
        return "self"
    if data[:4] == ELF_MAGIC:
        if len(data) >= 20 and data[4] == ELFCLASS64 and data[5] == ELFDATA2MSB \
                and struct.unpack_from(">H", data, 18)[0] == EM_PPC64:
            return "elf64-ppc64-be"
        return "elf"
    return "unknown"


def _cstr(table, offset):
    if offset >= len(table):
        return None
    end = table.find(b"\x00", offset)
    if end < 0:
        end = len(table)
    return table[offset:end].decode("utf-8", "replace")


def _range_ok(offset, size, total):
    return offset <= total and size <= total - offset


def analyze(data, source="<bytes>"):
    """Return a structured report dict for executable bytes."""
    report = {
        "source": source,
        "size": len(data),
        "kind": classify(data),
        "header": None,
        "entry": None,
        "program_headers": [],
        "sections": [],
        "needed_libraries": [],
        "imports": [],
        "exports": [],
        "prx": None,
        "relocations": [],
        "errors": [],
    }
    errors = report["errors"]
    if report["kind"] == "self":
        errors.append(
            "SELF container: signed or encrypted executable; "
            "decryption keys are required and this tool does not decrypt")
        return report
    if report["kind"] == "empty":
        errors.append("empty file: no executable header")
        return report
    if report["kind"] == "unknown":
        errors.append("unknown format: neither ELF nor SELF magic")
        return report
    if len(data) < EHDR_SIZE:
        errors.append(f"truncated ELF header: {len(data)} of {EHDR_SIZE} bytes")
        return report

    ident = data[:16]
    e_type, e_machine, e_version = struct.unpack_from(">HHI", data, 16)
    e_entry, e_phoff, e_shoff = struct.unpack_from(">QQQ", data, 24)
    e_flags, e_ehsize, e_phentsize, e_phnum = struct.unpack_from(">IHHH", data, 48)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(">HHH", data, 58)
    report["header"] = {
        "class": ident[4],
        "data_encoding": ident[5],
        "ident_version": ident[6],
        "osabi": ident[7],
        "type": ET_NAMES.get(e_type, e_type),
        "machine": e_machine,
        "version": e_version,
        "entry": e_entry,
        "phoff": e_phoff,
        "shoff": e_shoff,
        "flags": e_flags,
        "ehsize": e_ehsize,
        "phentsize": e_phentsize,
        "phnum": e_phnum,
        "shentsize": e_shentsize,
        "shnum": e_shnum,
        "shstrndx": e_shstrndx,
    }
    report["entry"] = e_entry
    if ident[4] != ELFCLASS64:
        errors.append(f"unsupported ELF class {ident[4]}: expected 64-bit (2)")
    if ident[5] != ELFDATA2MSB:
        errors.append(
            f"unsupported data encoding {ident[5]}: expected big-endian (2)")
        return report
    if e_machine != EM_PPC64:
        errors.append(
            f"unexpected machine {e_machine}: expected PowerPC64 ({EM_PPC64})")

    phdrs = _program_headers(data, e_phoff, e_phentsize, e_phnum, errors)
    report["program_headers"] = phdrs
    sections = _sections(data, e_shoff, e_shentsize, e_shnum, e_shstrndx, errors)
    report["sections"] = sections
    report["needed_libraries"] = _needed_libraries(data, phdrs, errors)
    imports, exports = _symbols(data, sections, errors)
    report["imports"] = imports
    report["exports"] = exports
    report["prx"] = prx.parse_prx(data, phdrs, sections, e_type, errors)
    report["relocations"] = prx.parse_relocations(data, phdrs, sections, errors)
    return report


def _program_headers(data, phoff, phentsize, phnum, errors):
    result = []
    if phnum == 0:
        return result
    if phentsize < PHDR_SIZE:
        errors.append(
            f"program header entry size {phentsize} below {PHDR_SIZE}")
        return result
    for i in range(phnum):
        offset = phoff + i * phentsize
        if not _range_ok(offset, PHDR_SIZE, len(data)):
            errors.append(f"program header {i} outside file at offset {offset}")
            break
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, \
            p_align = struct.unpack_from(">IIQQQQQQ", data, offset)
        if not _range_ok(p_offset, p_filesz, len(data)):
            errors.append(
                f"segment {i} ({PT_NAMES.get(p_type, p_type)}) file range "
                f"{p_offset}+{p_filesz} outside file of {len(data)} bytes")
        if p_memsz < p_filesz:
            errors.append(
                f"segment {i} memsz {p_memsz} smaller than filesz {p_filesz}")
        result.append({
            "index": i,
            "type": PT_NAMES.get(p_type, p_type),
            "type_id": p_type,
            "flags": "".join([
                "r" if p_flags & 4 else "-",
                "w" if p_flags & 2 else "-",
                "x" if p_flags & 1 else "-",
            ]),
            "offset": p_offset,
            "vaddr": p_vaddr,
            "paddr": p_paddr,
            "filesz": p_filesz,
            "memsz": p_memsz,
            "align": p_align,
        })
    return result


def _raw_section(data, shoff, shentsize, index, errors):
    offset = shoff + index * shentsize
    if not _range_ok(offset, SHDR_SIZE, len(data)):
        errors.append(f"section header {index} outside file at offset {offset}")
        return None
    name, s_type, flags, addr, s_offset, size, link, info, align, entsize = \
        struct.unpack_from(">IIQQQQIIQQ", data, offset)
    return {
        "index": index, "name_offset": name, "type_id": s_type,
        "flags": flags, "addr": addr, "offset": s_offset, "size": size,
        "link": link, "info": info, "align": align, "entsize": entsize,
    }


def _sections(data, shoff, shentsize, shnum, shstrndx, errors):
    if shoff == 0:
        return []
    if shentsize < SHDR_SIZE:
        errors.append(f"section header entry size {shentsize} below {SHDR_SIZE}")
        return []
    first = _raw_section(data, shoff, shentsize, 0, errors)
    if first is None:
        return []
    if shnum == 0:
        shnum = first["size"]
    if shstrndx == 0xFFFF:
        shstrndx = first["link"]
    raw = [first]
    for i in range(1, shnum):
        section = _raw_section(data, shoff, shentsize, i, errors)
        if section is None:
            break
        raw.append(section)
    names = b""
    if 0 <= shstrndx < len(raw):
        table = raw[shstrndx]
        if _range_ok(table["offset"], table["size"], len(data)):
            names = data[table["offset"]:table["offset"] + table["size"]]
        else:
            errors.append("section name string table outside file")
    elif shstrndx != 0:
        errors.append(f"section name table index {shstrndx} out of range")
    result = []
    for section in raw:
        if section["type_id"] != 8 and section["size"] and \
                not _range_ok(section["offset"], section["size"], len(data)):
            errors.append(
                f"section {section['index']} file range "
                f"{section['offset']}+{section['size']} outside file "
                f"of {len(data)} bytes")
        result.append({
            "index": section["index"],
            "name": _cstr(names, section["name_offset"]) or "",
            "type": SHT_NAMES.get(section["type_id"], section["type_id"]),
            "type_id": section["type_id"],
            "flags": section["flags"],
            "addr": section["addr"],
            "offset": section["offset"],
            "size": section["size"],
            "link": section["link"],
            "info": section["info"],
            "align": section["align"],
            "entsize": section["entsize"],
        })
    return result


def _vaddr_to_offset(phdrs, vaddr):
    for segment in phdrs:
        if segment["type"] != "PT_LOAD":
            continue
        start = segment["vaddr"]
        if start <= vaddr < start + segment["filesz"]:
            return segment["offset"] + (vaddr - start)
    return None


def _needed_libraries(data, phdrs, errors):
    needed_offsets = []
    strtab_vaddr = None
    strsz = None
    for segment in phdrs:
        if segment["type"] != "PT_DYNAMIC":
            continue
        offset = segment["offset"]
        end = min(offset + segment["filesz"], len(data))
        while offset + DYN_SIZE <= end:
            tag, value = struct.unpack_from(">qQ", data, offset)
            offset += DYN_SIZE
            if tag == 0:
                break
            if tag == 1:
                needed_offsets.append(value)
            elif tag == 5:
                strtab_vaddr = value
            elif tag == 10:
                strsz = value
    if not needed_offsets:
        return []
    if strtab_vaddr is None:
        errors.append("DT_NEEDED present without DT_STRTAB")
        return []
    strtab_offset = _vaddr_to_offset(phdrs, strtab_vaddr)
    if strtab_offset is None:
        errors.append(
            f"DT_STRTAB address {strtab_vaddr:#x} not inside a PT_LOAD segment")
        return []
    size = strsz if strsz is not None else len(data) - strtab_offset
    if not _range_ok(strtab_offset, size, len(data)):
        errors.append("dynamic string table outside file")
        size = max(0, len(data) - strtab_offset)
    table = data[strtab_offset:strtab_offset + size]
    libraries = []
    for name_offset in needed_offsets:
        name = _cstr(table, name_offset)
        if name is None:
            errors.append(f"DT_NEEDED name offset {name_offset} outside string table")
        else:
            libraries.append(name)
    return libraries


def _symbols(data, sections, errors):
    imports = []
    exports = []
    seen_imports = set()
    seen_exports = set()
    for section in sections:
        if section["type"] not in ("SHT_DYNSYM", "SHT_SYMTAB"):
            continue
        entsize = section["entsize"] or SYM_SIZE
        if entsize < SYM_SIZE:
            errors.append(
                f"symbol entry size {entsize} below {SYM_SIZE} "
                f"in section {section['name']}")
            continue
        link = section["link"]
        if not (0 <= link < len(sections)):
            errors.append(
                f"symbol section {section['name']} links to missing "
                f"string table {link}")
            continue
        table_section = sections[link]
        if not _range_ok(table_section["offset"], table_section["size"],
                         len(data)):
            continue
        names = data[table_section["offset"]:
                     table_section["offset"] + table_section["size"]]
        count = section["size"] // entsize
        for i in range(count):
            offset = section["offset"] + i * entsize
            if not _range_ok(offset, SYM_SIZE, len(data)):
                errors.append(
                    f"symbol {i} in section {section['name']} outside file")
                break
            name_offset, info, _other, shndx, value, size = \
                struct.unpack_from(">IBBHQQ", data, offset)
            name = _cstr(names, name_offset) if name_offset else ""
            if not name:
                continue
            bind = info >> 4
            symbol = {
                "name": name,
                "bind": STB_NAMES.get(bind, bind),
                "type": STT_NAMES.get(info & 0xF, info & 0xF),
                "section_index": shndx,
                "value": value,
                "size": size,
            }
            if shndx == 0:
                if name not in seen_imports:
                    seen_imports.add(name)
                    imports.append(symbol)
            elif bind in (1, 2):
                if name not in seen_exports:
                    seen_exports.add(name)
                    exports.append(symbol)
    imports.sort(key=lambda item: item["name"])
    exports.sort(key=lambda item: item["name"])
    return imports, exports


def analyze_file(path):
    with open(path, "rb") as handle:
        return analyze(handle.read(), os.path.abspath(path))


def format_text(report):
    lines = [
        f"source: {report['source']}",
        f"size: {report['size']} bytes",
        f"kind: {report['kind']}",
    ]
    if report["header"]:
        header = report["header"]
        lines.append(
            f"header: type={header['type']} machine={header['machine']} "
            f"entry={report['entry']:#x} phnum={header['phnum']} "
            f"shnum={header['shnum']}")
    for segment in report["program_headers"]:
        lines.append(
            f"segment {segment['index']}: {segment['type']} "
            f"{segment['flags']} offset={segment['offset']:#x} "
            f"vaddr={segment['vaddr']:#x} filesz={segment['filesz']} "
            f"memsz={segment['memsz']}")
    for section in report["sections"]:
        lines.append(
            f"section {section['index']}: {section['name'] or '(unnamed)'} "
            f"{section['type']} offset={section['offset']:#x} "
            f"size={section['size']}")
    for library in report["needed_libraries"]:
        lines.append(f"needed library: {library}")
    for symbol in report["imports"]:
        lines.append(f"import: {symbol['name']} ({symbol['bind']} {symbol['type']})")
    for symbol in report["exports"]:
        lines.append(
            f"export: {symbol['name']} ({symbol['bind']} {symbol['type']}) "
            f"value={symbol['value']:#x} size={symbol['size']}")
    if report["prx"]:
        info = report["prx"]["info"]
        lines.append(
            f"prx: source={info['source']} name={info.get('name', '')}")
        for library in report["prx"]["exports"]:
            lines.append(
                f"prx export library: {library['library']} "
                f"func={library['num_func']} var={library['num_var']} "
                f"tls={library['num_tls']} nids="
                + ",".join(f"{nid:#010x}" for nid in library["nids"]))
        for library in report["prx"]["imports"]:
            lines.append(
                f"prx import library: {library['library']} "
                f"func={library['num_func']} var={library['num_var']} "
                f"tls={library['num_tls']} func_nids="
                + ",".join(f"{nid:#010x}" for nid in library["func_nids"]))
    if report["relocations"]:
        by_type = {}
        for reloc in report["relocations"]:
            by_type[reloc["type"]] = by_type.get(reloc["type"], 0) + 1
        lines.append(
            f"relocations: {len(report['relocations'])} "
            + " ".join(f"{name}={count}" for name, count in sorted(
                by_type.items(), key=lambda item: str(item[0]))))
    for error in report["errors"]:
        lines.append(f"error: {error}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="decrypted EBOOT.BIN or ELF from your own copy")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        report = analyze_file(args.path)
    except FileNotFoundError:
        print(f"not found: {args.path}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"unreadable: {args.path}: {exc.strerror}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, ensure_ascii=False) if args.json
          else format_text(report))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
