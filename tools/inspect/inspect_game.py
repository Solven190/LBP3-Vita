#!/usr/bin/env python3
"""Inspect a user's own PS3 game folder or ISO without modifying it.

Reports the file tree and sizes, whether EBOOT.BIN and PARAM.SFO are
present, the EBOOT.BIN kind from its first bytes, and the plain-text
fields inside PARAM.SFO. It uses no keys, decrypts nothing, and never
writes into the inspected copy.
"""

import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "elf"))
from analyze_elf import classify as classify_eboot

SECTOR = 2048
SFO_MAGIC = b"\x00PSF"
SFO_FORMAT_UTF8_SPECIAL = 0x0004
SFO_FORMAT_UTF8 = 0x0204
SFO_FORMAT_INT32 = 0x0404


def parse_param_sfo(data):
    """Return (fields, errors) from PARAM.SFO bytes."""
    fields = {}
    errors = []
    if len(data) < 20 or data[:4] != SFO_MAGIC:
        return fields, ["PARAM.SFO: bad magic or truncated header"]
    try:
        _version, key_offset, data_offset, count = struct.unpack_from("<IIII", data, 4)
    except struct.error:
        return fields, ["PARAM.SFO: truncated header"]
    index_end = 20 + count * 16
    if index_end > len(data) or key_offset > len(data) or data_offset > len(data):
        return fields, ["PARAM.SFO: table offsets outside file"]
    for i in range(count):
        entry = 20 + i * 16
        key_rel, fmt, used, total, data_rel = struct.unpack_from("<HHIII", data, entry)
        key_start = key_offset + key_rel
        key_end = data.find(b"\x00", key_start)
        if key_end < 0 or key_end > len(data):
            errors.append(f"PARAM.SFO: entry {i} key outside file")
            continue
        try:
            key = data[key_start:key_end].decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"PARAM.SFO: entry {i} key is not UTF-8")
            continue
        start = data_offset + data_rel
        end = start + used
        if end > len(data) or used > total:
            errors.append(f"PARAM.SFO: entry {key} data outside file")
            continue
        raw = data[start:end]
        if fmt in (SFO_FORMAT_UTF8, SFO_FORMAT_UTF8_SPECIAL):
            fields[key] = raw.rstrip(b"\x00").decode("utf-8", "replace")
        elif fmt == SFO_FORMAT_INT32 and used >= 4:
            fields[key] = struct.unpack_from("<i", raw, 0)[0]
        else:
            fields[key] = {"format": fmt, "bytes": used}
    return fields, errors


def _record_path(path):
    return path.replace(os.sep, "/")


def inspect_folder(root):
    files = []
    errors = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames):
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                errors.append(f"symlink not followed: {_record_path(os.path.relpath(full, root))}")
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = _record_path(os.path.relpath(full, root))
            if os.path.islink(full):
                errors.append(f"symlink not followed: {rel}")
                continue
            try:
                size = os.path.getsize(full)
            except OSError as exc:
                errors.append(f"unreadable: {rel}: {exc.strerror}")
                continue
            files.append({"path": rel, "size": size})
    sfo = _read_folder_sfo(root, files, errors)
    eboot_kind = _read_folder_eboot_kind(root, files, errors)
    return _report("folder", root, files, sfo, errors, eboot_kind)


def _read_folder_eboot_kind(root, files, errors):
    for item in files:
        if item["path"].upper().endswith("EBOOT.BIN"):
            try:
                with open(os.path.join(root, item["path"]), "rb") as handle:
                    return classify_eboot(handle.read(64))
            except OSError as exc:
                errors.append(f"unreadable: {item['path']}: {exc.strerror}")
                return "unknown"
    return None


def _read_folder_sfo(root, files, errors):
    for item in files:
        if item["path"].upper().endswith("PARAM.SFO"):
            try:
                with open(os.path.join(root, item["path"]), "rb") as handle:
                    fields, sfo_errors = parse_param_sfo(handle.read())
            except OSError as exc:
                errors.append(f"unreadable: {item['path']}: {exc.strerror}")
                return {}
            errors.extend(sfo_errors)
            return fields
    return {}


def _iso_records(handle, extent, size):
    """Yield (name, extent, size, is_dir) from one ISO9660 directory."""
    handle.seek(extent * SECTOR)
    data = handle.read(size)
    pos = 0
    while pos < len(data):
        length = data[pos]
        if length == 0:
            pos = (pos // SECTOR + 1) * SECTOR
            continue
        if pos + length > len(data) or length < 34:
            break
        record = data[pos:pos + length]
        extent_le = struct.unpack_from("<I", record, 2)[0]
        size_le = struct.unpack_from("<I", record, 10)[0]
        flags = record[25]
        name_len = record[32]
        raw_name = record[33:33 + name_len]
        pos += length
        if raw_name in (b"\x00", b"\x01"):
            continue
        name = raw_name.decode("utf-8", "replace")
        if ";" in name:
            name = name.split(";", 1)[0]
        yield name, extent_le, size_le, bool(flags & 0x02)


def inspect_iso(path):
    files = []
    errors = []
    sfo_fields = {}
    with open(path, "rb") as handle:
        handle.seek(16 * SECTOR)
        descriptor = handle.read(SECTOR)
        if len(descriptor) < 190 or descriptor[0] != 1 or descriptor[1:6] != b"CD001":
            return _report("iso", os.path.abspath(path), [], {},
                           ["not an ISO9660 image: no primary volume descriptor"])
        root_record = descriptor[156:156 + descriptor[156]]
        root_extent = struct.unpack_from("<I", root_record, 2)[0]
        root_size = struct.unpack_from("<I", root_record, 10)[0]
        stack = [("", root_extent, root_size)]
        sfo_location = None
        eboot_location = None
        while stack:
            prefix, extent, size = stack.pop()
            for name, child_extent, child_size, is_dir in _iso_records(handle, extent, size):
                rel = f"{prefix}/{name}" if prefix else name
                if is_dir:
                    stack.append((rel, child_extent, child_size))
                else:
                    files.append({"path": rel, "size": child_size})
                    if name.upper() == "PARAM.SFO":
                        sfo_location = (child_extent, child_size)
                    if name.upper() == "EBOOT.BIN":
                        eboot_location = (child_extent, child_size)
        files.sort(key=lambda item: item["path"])
        if sfo_location:
            handle.seek(sfo_location[0] * SECTOR)
            fields, sfo_errors = parse_param_sfo(handle.read(sfo_location[1]))
            sfo_fields = fields
            errors.extend(sfo_errors)
        eboot_kind = None
        if eboot_location:
            handle.seek(eboot_location[0] * SECTOR)
            eboot_kind = classify_eboot(handle.read(min(eboot_location[1], 64)))
    return _report("iso", os.path.abspath(path), files, sfo_fields, errors,
                   eboot_kind)


def _report(kind, source, files, sfo_fields, errors, eboot_kind=None):
    upper_paths = [item["path"].upper() for item in files]
    return {
        "kind": kind,
        "source": source,
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
        "has_eboot": any(p.endswith("EBOOT.BIN") for p in upper_paths),
        "eboot_kind": eboot_kind,
        "has_param_sfo": any(p.endswith("PARAM.SFO") for p in upper_paths),
        "param_sfo": sfo_fields,
        "files": files,
        "errors": errors,
    }


def inspect(path):
    if os.path.isdir(path):
        return inspect_folder(path)
    if os.path.isfile(path):
        return inspect_iso(path)
    raise FileNotFoundError(path)


def format_text(report):
    lines = [
        f"kind: {report['kind']}",
        f"source: {report['source']}",
        f"files: {report['file_count']}  total bytes: {report['total_bytes']}",
        "EBOOT.BIN: " + (f"present ({report['eboot_kind']})"
                         if report["has_eboot"] else "missing"),
        f"PARAM.SFO: {'present' if report['has_param_sfo'] else 'missing'}",
    ]
    for key in sorted(report["param_sfo"]):
        lines.append(f"  {key}: {report['param_sfo'][key]}")
    for item in report["files"]:
        lines.append(f"{item['size']:>12}  {item['path']}")
    for error in report["errors"]:
        lines.append(f"error: {error}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="game folder or ISO from your own copy")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        report = inspect(args.path)
    except FileNotFoundError:
        print(f"not found: {args.path}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, ensure_ascii=False) if args.json
          else format_text(report))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
