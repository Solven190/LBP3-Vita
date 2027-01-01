#!/usr/bin/env python3
"""Extract named files from a user's own PS3 game folder or ISO.

Copies only the files asked for, by relative path, into a private
working folder. It uses no keys, decrypts nothing, refuses paths that
escape the source or the destination, and refuses to overwrite an
existing file unless asked explicitly. The report names every file
extracted with its size and SHA-256 hash.
"""

import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "inspect"))
from inspect_game import SECTOR, _iso_records

CHUNK = 1024 * 1024


class ExtractError(Exception):
    """A named refusal: the message says which file and why."""


def validate_requested(path):
    """Return the normalized relative path, or raise ExtractError."""
    if not path or "\x00" in path:
        raise ExtractError(f"bad path: {path!r}")
    if "\\" in path:
        raise ExtractError(f"bad path (use / separators): {path}")
    if os.path.isabs(path) or path.startswith("/"):
        raise ExtractError(f"absolute path refused: {path}")
    parts = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ExtractError(f"path escapes the copy: {path}")
        parts.append(part)
    if not parts:
        raise ExtractError(f"bad path: {path!r}")
    return "/".join(parts)


def _inside(root, target):
    root = os.path.abspath(root)
    target = os.path.abspath(target)
    return target == root or target.startswith(root + os.sep)


def _match(requested, available):
    """Exact match, else a unique case-insensitive match, else None."""
    if requested in available:
        return requested
    lowered = [name for name in available
               if name.lower() == requested.lower()]
    return lowered[0] if len(lowered) == 1 else None


def _folder_index(root):
    index = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames
                       if not os.path.islink(os.path.join(dirpath, name))]
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            index[rel] = full
    return index


def _iso_index(handle):
    handle.seek(16 * SECTOR)
    descriptor = handle.read(SECTOR)
    if len(descriptor) < 190 or descriptor[0] != 1 \
            or descriptor[1:6] != b"CD001":
        raise ExtractError("not an ISO9660 image: no primary volume descriptor")
    root_record = descriptor[156:156 + descriptor[156]]
    root_extent = struct.unpack_from("<I", root_record, 2)[0]
    root_size = struct.unpack_from("<I", root_record, 10)[0]
    index = {}
    stack = [("", root_extent, root_size)]
    while stack:
        prefix, extent, size = stack.pop()
        for name, child_extent, child_size, is_dir in \
                _iso_records(handle, extent, size):
            rel = f"{prefix}/{name}" if prefix else name
            if is_dir:
                stack.append((rel, child_extent, child_size))
            else:
                index[rel] = (child_extent, child_size)
    return index


def _stream_copy(read_chunk, dest_path, chunk_size):
    """Write chunks to a temp file beside the target, then rename."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    temp_path = dest_path + ".part"
    digest = hashlib.sha256()
    total = 0
    try:
        with open(temp_path, "wb") as out:
            while True:
                chunk = read_chunk(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
                total += len(chunk)
                out.write(chunk)
        os.replace(temp_path, dest_path)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return total, digest.hexdigest()


def extract(source, dest_root, requested, overwrite=False, chunk_size=CHUNK):
    """Extract requested relative paths; return a report dict.

    Every request is validated before anything is written, so a bad
    request extracts nothing instead of leaving a half-finished tree.
    """
    dest_root = os.path.abspath(dest_root)
    errors = []
    plan = []  # (source path, destination path)
    wanted = []
    for raw in requested:
        try:
            wanted.append(validate_requested(raw))
        except ExtractError as exc:
            errors.append(str(exc))
    if len(set(wanted)) != len(wanted):
        errors.append("duplicate file requested")

    is_folder = os.path.isdir(source)
    handle = None
    if is_folder:
        source_root = os.path.abspath(source)
        if _inside(source_root, dest_root):
            errors.append("destination is inside the game copy; refused")
        index = _folder_index(source_root)
        kind = "folder"
    elif os.path.isfile(source):
        handle = open(source, "rb")
        try:
            index = _iso_index(handle)
        except ExtractError as exc:
            handle.close()
            return _report("iso", source, dest_root, [], [str(exc)])
        kind = "iso"
    else:
        raise FileNotFoundError(source)

    try:
        for name in wanted:
            actual = _match(name, index)
            if actual is None:
                errors.append(f"missing in copy: {name}")
                continue
            dest_path = os.path.join(dest_root, *actual.split("/"))
            if not _inside(dest_root, dest_path):
                errors.append(f"destination escapes working folder: {name}")
                continue
            if os.path.islink(dest_path):
                errors.append(f"destination is a symlink; refused: {actual}")
                continue
            if os.path.exists(dest_path) and not overwrite:
                errors.append(f"already exists (use --overwrite): {actual}")
                continue
            if is_folder and os.path.islink(index[actual]):
                errors.append(f"source is a symlink; refused: {actual}")
                continue
            plan.append((actual, dest_path))

        if errors:
            return _report(kind, source, dest_root, [], errors)

        extracted = []
        for actual, dest_path in plan:
            if is_folder:
                with open(index[actual], "rb") as src:
                    size, digest = _stream_copy(src.read, dest_path, chunk_size)
            else:
                extent, size_in_iso = index[actual]
                handle.seek(extent * SECTOR)
                remaining = [size_in_iso]

                def read_chunk(count, remaining=remaining):
                    if remaining[0] <= 0:
                        return b""
                    data = handle.read(min(count, remaining[0]))
                    remaining[0] -= len(data)
                    return data

                size, digest = _stream_copy(read_chunk, dest_path, chunk_size)
                if size != size_in_iso:
                    errors.append(f"short read from ISO: {actual} "
                                  f"({size} of {size_in_iso} bytes)")
            extracted.append({"path": actual, "size": size, "sha256": digest})
        return _report(kind, source, dest_root, extracted, errors)
    finally:
        if handle is not None:
            handle.close()


def _report(kind, source, dest_root, extracted, errors):
    return {
        "kind": kind,
        "source": os.path.abspath(source),
        "destination": dest_root,
        "file_count": len(extracted),
        "total_bytes": sum(item["size"] for item in extracted),
        "files": extracted,
        "errors": errors,
    }


def format_text(report):
    lines = [
        f"kind: {report['kind']}",
        f"source: {report['source']}",
        f"destination: {report['destination']}",
        f"extracted: {report['file_count']}  "
        f"total bytes: {report['total_bytes']}",
    ]
    for item in report["files"]:
        lines.append(f"{item['size']:>12}  {item['sha256']}  {item['path']}")
    for error in report["errors"]:
        lines.append(f"error: {error}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="game folder or ISO from your own copy")
    parser.add_argument("destination", help="private working folder")
    parser.add_argument("--file", action="append", required=True,
                        dest="files", metavar="PATH",
                        help="relative path to extract; repeat per file")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace files that already exist")
    parser.add_argument("--json", action="store_true",
                        help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        report = extract(args.source, args.destination, args.files,
                         overwrite=args.overwrite)
    except FileNotFoundError:
        print(f"not found: {args.source}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, ensure_ascii=False) if args.json
          else format_text(report))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
