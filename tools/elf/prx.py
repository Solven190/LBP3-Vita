"""Parse PS3 PRX structures inside a decrypted ELF64 PowerPC executable.

Structures follow the public PS3 developer wiki documentation of the
PRX format (module info version 0, library entry and stub tables, and
SCE PPU relocations), cross-checked against the MIT-licensed ps3recomp
study copy. No code or NID tables are copied; NIDs are reported as
numbers only.

Read-only: every table range is validated against the file size, and
anything truncated, outside the file or absurd is named as an error
and not followed.
"""

import struct

ET_SCE_PPURELEXEC = 0xFFA4
PT_LOAD = 1
PT_PROC_PRX_PARAM = 0x60000002
PT_SCE_PPURELA = 0x700000A4
SHT_RELA = 4
SHT_SCE_PPURELA = 0x700000A4
PROC_PRX_PARAM_MAGIC = 0x1B434CEC
MODULE_INFO_SIZE = 0x34
LIBENT_MIN_SIZE = 0x1C
LIBSTUB_MIN_SIZE = 0x2C
RELA_SIZE = 24
MAX_TABLE_ENTRIES = 100000
MAX_NAME_SCAN = 256

RELA_TYPE_NAMES = {
    0: "R_PPC64_NONE", 1: "R_PPC64_ADDR32", 4: "R_PPC64_ADDR16_LO",
    5: "R_PPC64_ADDR16_HI", 6: "R_PPC64_ADDR16_HA", 10: "R_PPC64_REL24",
    11: "R_PPC64_REL14", 47: "R_PPC64_TOC16", 48: "R_PPC64_TOC16_LO",
    49: "R_PPC64_TOC16_HI", 50: "R_PPC64_TOC16_HA",
}


def _range_ok(offset, size, total):
    return offset <= total and size <= total - offset


def _vaddr_to_offset(phdrs, vaddr):
    for segment in phdrs:
        if segment["type_id"] != PT_LOAD:
            continue
        start = segment["vaddr"]
        if start <= vaddr < start + segment["filesz"]:
            return segment["offset"] + (vaddr - start)
    return None


def _read_name(data, phdrs, vaddr, what, errors):
    if vaddr == 0:
        return ""
    offset = _vaddr_to_offset(phdrs, vaddr)
    if offset is None:
        errors.append(f"{what} name address {vaddr:#x} not inside a PT_LOAD segment")
        return ""
    end = data.find(b"\x00", offset, min(len(data), offset + MAX_NAME_SCAN))
    if end < 0:
        errors.append(f"{what} name at {vaddr:#x} has no terminator within "
                      f"{MAX_NAME_SCAN} bytes")
        end = min(len(data), offset + MAX_NAME_SCAN)
    return data[offset:end].decode("utf-8", "replace")


def _read_u32_table(data, phdrs, vaddr, count, what, errors):
    """Read count big-endian u32 values, or name the error and return []."""
    if count == 0:
        return []
    if count > MAX_TABLE_ENTRIES:
        errors.append(f"{what} count {count} is absurd, table not followed")
        return []
    if vaddr == 0:
        errors.append(f"{what} table address is null for {count} entries")
        return []
    offset = _vaddr_to_offset(phdrs, vaddr)
    if offset is None:
        errors.append(f"{what} table address {vaddr:#x} not inside a PT_LOAD segment")
        return []
    if not _range_ok(offset, count * 4, len(data)):
        errors.append(
            f"{what} table of {count} entries at {vaddr:#x} runs outside "
            f"file of {len(data)} bytes")
        return []
    return list(struct.unpack_from(f">{count}I", data, offset))


def _table_range(data, phdrs, start_vaddr, end_vaddr, what, errors):
    """Convert a vaddr table range to file offsets, or (None, None)."""
    if start_vaddr == 0 and end_vaddr == 0:
        return None, None
    if end_vaddr < start_vaddr:
        errors.append(
            f"{what} table end {end_vaddr:#x} before start {start_vaddr:#x}")
        return None, None
    if start_vaddr == end_vaddr:
        return None, None
    start = _vaddr_to_offset(phdrs, start_vaddr)
    # The end address may sit exactly at the end of a segment.
    end = _vaddr_to_offset(phdrs, end_vaddr - 1)
    if start is None or end is None:
        errors.append(
            f"{what} table range {start_vaddr:#x}..{end_vaddr:#x} "
            "not inside a PT_LOAD segment")
        return None, None
    return start, end + 1


def _parse_libent(data, phdrs, start, end, errors):
    exports = []
    offset = start
    index = 0
    while offset < end:
        if not _range_ok(offset, LIBENT_MIN_SIZE, len(data)) or \
                offset + LIBENT_MIN_SIZE > end:
            errors.append(f"libent entry {index} truncated at offset {offset}")
            break
        size = data[offset]
        auxattribute = data[offset + 1]
        version, attribute, nfunc, nvar, ntls = struct.unpack_from(
            ">HHHHH", data, offset + 2)
        hashinfo, hashinfotls = data[offset + 12], data[offset + 13]
        nidaltsets = data[offset + 15]
        libname, nid_table, entry_table = struct.unpack_from(
            ">III", data, offset + 16)
        if size < LIBENT_MIN_SIZE:
            errors.append(
                f"libent entry {index} size {size} below {LIBENT_MIN_SIZE}")
            break
        if offset + size > end:
            errors.append(
                f"libent entry {index} size {size} runs past table end")
            break
        total = nfunc + nvar + ntls
        name = _read_name(data, phdrs, libname, f"libent entry {index}", errors)
        nids = _read_u32_table(data, phdrs, nid_table, total,
                               f"libent entry {index} NID", errors)
        entries = _read_u32_table(data, phdrs, entry_table, total,
                                  f"libent entry {index} entry", errors)
        exports.append({
            "library": name,
            "version": version,
            "attribute": attribute,
            "auxattribute": auxattribute,
            "hashinfo": hashinfo,
            "hashinfotls": hashinfotls,
            "nidaltsets": nidaltsets,
            "num_func": nfunc,
            "num_var": nvar,
            "num_tls": ntls,
            "nids": nids,
            "entries": entries,
        })
        offset += size
        index += 1
    return exports


def _parse_libstub(data, phdrs, start, end, errors):
    imports = []
    offset = start
    index = 0
    while offset < end:
        if not _range_ok(offset, LIBSTUB_MIN_SIZE, len(data)) or \
                offset + LIBSTUB_MIN_SIZE > end:
            errors.append(f"libstub entry {index} truncated at offset {offset}")
            break
        # Documented libstub layout: one-byte size, one reserved byte,
        # then version, attribute and the three counts as u16 each.
        size = data[offset]
        version, attribute, nfunc, nvar, ntls = struct.unpack_from(
            ">HHHHH", data, offset + 2)
        libname, func_nid, func_entry, var_nid, var_entry, tls_nid, \
            tls_entry = struct.unpack_from(">IIIIIII", data, offset + 16)
        if size < LIBSTUB_MIN_SIZE:
            errors.append(
                f"libstub entry {index} size {size} below {LIBSTUB_MIN_SIZE}")
            break
        if offset + size > end:
            errors.append(
                f"libstub entry {index} size {size} runs past table end")
            break
        name = _read_name(data, phdrs, libname, f"libstub entry {index}", errors)
        what = f"libstub entry {index}"
        imports.append({
            "library": name,
            "version": version,
            "attribute": attribute,
            "num_func": nfunc,
            "num_var": nvar,
            "num_tls": ntls,
            "func_nids": _read_u32_table(data, phdrs, func_nid, nfunc,
                                         f"{what} function NID", errors),
            "func_entries": _read_u32_table(data, phdrs, func_entry, nfunc,
                                            f"{what} function entry", errors),
            "var_nids": _read_u32_table(data, phdrs, var_nid, nvar,
                                        f"{what} variable NID", errors),
            "var_entries": _read_u32_table(data, phdrs, var_entry, nvar,
                                           f"{what} variable entry", errors),
            "tls_nids": _read_u32_table(data, phdrs, tls_nid, ntls,
                                        f"{what} TLS NID", errors),
            "tls_entries": _read_u32_table(data, phdrs, tls_entry, ntls,
                                           f"{what} TLS entry", errors),
        })
        offset += size
        index += 1
    return imports


def _parse_module_info(data, offset, errors):
    if not _range_ok(offset, MODULE_INFO_SIZE, len(data)):
        errors.append(
            f"module info at offset {offset} truncated: "
            f"needs {MODULE_INFO_SIZE} bytes")
        return None
    modattr = struct.unpack_from(">H", data, offset)[0]
    modver = [data[offset + 2], data[offset + 3]]
    raw_name = data[offset + 4:offset + 31]
    name = raw_name.split(b"\x00", 1)[0].decode("utf-8", "replace")
    infover = data[offset + 31]
    gp_value, ent_top, ent_btm, stub_top, stub_btm = struct.unpack_from(
        ">IIIII", data, offset + 32)
    return {
        "attributes": modattr,
        "version": modver,
        "name": name,
        "info_version": infover,
        "gp_value": gp_value,
        "libent_top": ent_top,
        "libent_bottom": ent_btm,
        "libstub_top": stub_top,
        "libstub_bottom": stub_btm,
    }


def _locate_tables(data, phdrs, sections, e_type, errors):
    """Return (module_info, ent_range, stub_range) as vaddr ranges."""
    for segment in phdrs:
        if segment["type_id"] != PT_PROC_PRX_PARAM:
            continue
        offset, filesz = segment["offset"], segment["filesz"]
        if filesz < 0x20 or not _range_ok(offset, 0x20, len(data)):
            errors.append("proc PRX param segment truncated below 32 bytes")
            return None, None, None
        size, magic, version = struct.unpack_from(">III", data, offset)
        if magic != PROC_PRX_PARAM_MAGIC:
            errors.append(
                f"proc PRX param magic {magic:#010x} is not "
                f"{PROC_PRX_PARAM_MAGIC:#010x}, tables not followed")
            return None, None, None
        ent_start, ent_end, stub_start, stub_end = struct.unpack_from(
            ">IIII", data, offset + 16)
        info = {"source": "proc_prx_param", "size": size, "version": version,
                "libent_top": ent_start, "libent_bottom": ent_end,
                "libstub_top": stub_start, "libstub_bottom": stub_end}
        return info, (ent_start, ent_end), (stub_start, stub_end)

    if e_type == ET_SCE_PPURELEXEC:
        offset = None
        for section in sections:
            if section["name"] == ".sceModuleInfo":
                offset = section["offset"]
                break
        if offset is None:
            for segment in phdrs:
                if segment["type_id"] == PT_LOAD and segment["filesz"]:
                    # Documented PRX layout: the first load segment's
                    # p_paddr is the module info file offset.
                    offset = segment["paddr"] & 0xFFFFFFFF
                    break
        if offset is None:
            errors.append("PRX executable without a load segment for module info")
            return None, None, None
        info = _parse_module_info(data, offset, errors)
        if info is None:
            return None, None, None
        info["source"] = "module_info"
        return info, (info["libent_top"], info["libent_bottom"]), \
            (info["libstub_top"], info["libstub_bottom"])

    ent = stub = None
    for section in sections:
        if section["name"] == ".lib.ent":
            ent = (section["addr"], section["addr"] + section["size"])
        elif section["name"] == ".lib.stub":
            stub = (section["addr"], section["addr"] + section["size"])
    if ent or stub:
        return {"source": "sections"}, ent, stub
    return None, None, None


def parse_prx(data, phdrs, sections, e_type, errors):
    """Return the PRX report dict, or None when no PRX tables exist."""
    info, ent_range, stub_range = _locate_tables(
        data, phdrs, sections, e_type, errors)
    if info is None:
        return None
    exports = []
    imports = []
    if ent_range:
        start, end = _table_range(data, phdrs, ent_range[0], ent_range[1],
                                  "libent", errors)
        if start is not None:
            exports = _parse_libent(data, phdrs, start, end, errors)
    if stub_range:
        start, end = _table_range(data, phdrs, stub_range[0], stub_range[1],
                                  "libstub", errors)
        if start is not None:
            imports = _parse_libstub(data, phdrs, start, end, errors)
    return {"info": info, "exports": exports, "imports": imports}


def _parse_rela_table(data, offset, size, source, phnum, errors, kind):
    entries = []
    if size % RELA_SIZE:
        errors.append(
            f"{source} relocation table size {size} is not a multiple "
            f"of {RELA_SIZE}")
    count = size // RELA_SIZE
    if count > MAX_TABLE_ENTRIES:
        errors.append(
            f"{source} relocation count {count} is absurd, table not followed")
        return entries
    if not _range_ok(offset, count * RELA_SIZE, len(data)):
        errors.append(
            f"{source} relocation table at offset {offset} runs outside "
            f"file of {len(data)} bytes")
        return entries
    for i in range(count):
        r_offset, r_info, r_addend = struct.unpack_from(
            ">QQq", data, offset + i * RELA_SIZE)
        r_type = r_info & 0xFFFFFFFF
        r_sym = r_info >> 32
        # Documented SCE encoding: low byte is the segment to patch,
        # the next bits are the segment whose base the addend uses,
        # and the top bit is set on early files for an unknown reason.
        patched_segment = r_sym & 0xFF
        symbol_segment = (r_sym >> 8) & 0x7FFFFF
        unknown_flag = bool(r_sym & 0x80000000)
        if kind == "sce_ppu" and \
                (patched_segment >= phnum or symbol_segment >= phnum):
            errors.append(
                f"{source} relocation {i} segment index "
                f"patched={patched_segment} symbol={symbol_segment} "
                f"outside {phnum} program headers")
        entries.append({
            "source": source,
            "kind": kind,
            "unknown_flag": unknown_flag,
            "offset": r_offset,
            "type": RELA_TYPE_NAMES.get(r_type, r_type),
            "type_id": r_type,
            "patched_segment": patched_segment,
            "symbol_segment": symbol_segment,
            "addend": r_addend,
        })
    return entries


def parse_relocations(data, phdrs, sections, errors):
    """Parse SCE PPU RELA tables from segments and sections."""
    entries = []
    for segment in phdrs:
        if segment["type_id"] == PT_SCE_PPURELA and segment["filesz"]:
            entries += _parse_rela_table(
                data, segment["offset"], segment["filesz"],
                f"segment {segment['index']}", len(phdrs), errors,
                "sce_ppu")
    for section in sections:
        if section["type_id"] in (SHT_RELA, SHT_SCE_PPURELA) and section["size"]:
            if section["entsize"] and section["entsize"] != RELA_SIZE:
                errors.append(
                    f"section {section['name']} relocation entry size "
                    f"{section['entsize']} is not {RELA_SIZE}")
                continue
            kind = "sce_ppu" if section["type_id"] == SHT_SCE_PPURELA \
                else "standard"
            entries += _parse_rela_table(
                data, section["offset"], section["size"],
                f"section {section['name']}", len(phdrs), errors, kind)
    return entries
