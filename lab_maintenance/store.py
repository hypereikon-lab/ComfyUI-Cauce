"""One-project maintenance of generated media. The permit lives with the installed pack."""
import hashlib
import json
import os
import shutil
import socket
import stat
from pathlib import Path

FORMATS = {'.safetensors', '.latent', '.mp4', '.webm', '.mov', '.mkv', '.png',
           '.webp', '.jpg', '.jpeg', '.exr', '.flac', '.wav', '.gif'}
REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & REPARSE)


def directory(path):
    info = path.lstat()
    if linked(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'Unexpected directory: {path}')
    return info


def identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def inventory(output):
    output = Path(output).absolute()
    directory(output)
    root = output/'inside-valdivia'
    directory(root)
    pending = [root]
    files = {}
    skipped = 0
    other_types = {}
    while pending:
        current = pending.pop()
        directory(current)
        with os.scandir(current) as entries:
            for entry in entries:
                path = Path(entry.path)
                # DirEntry.stat can report zero file identity and link count on Windows.
                info = path.lstat()
                if linked(info):
                    skipped += 1
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path.suffix.lower() in FORMATS:
                    files[path.relative_to(root).as_posix()] = identity(info)
                else:
                    skipped += 1
                    ext = path.suffix.lower() or "(no suffix)"
                    other_types[ext] = other_types.get(ext, 0) + 1
    payload = json.dumps([socket.gethostname(), str(root), files], sort_keys=True).encode()
    report = dict(root=str(root), files=len(files), skipped=skipped, other_types=other_types,
                  logical_bytes=sum(row[2] for row in files.values()),
                  disk_free_bytes=shutil.disk_usage(root).free,
                  snapshot=hashlib.sha256(payload).hexdigest())
    return root, files, report


def purge(output, request, permit):
    root, files, before = inventory(output)
    if not files or request != before['snapshot'] or permit != request:
        raise ValueError('An exact nonempty snapshot and matching installed permit are required.')
    removed = 0
    logical_bytes = 0
    error = None
    for name, expected in sorted(files.items()):
        path = root/name
        try:
            directory(root.parent)
            directory(root)
            parent = root
            for part in Path(name).parts[:-1]:
                parent /= part
                directory(parent)
            info = path.lstat()
            if linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or identity(info) != expected:
                raise ValueError(f'Changed file: {name}')
            path.unlink()
            logical_bytes += expected[2]
            removed += 1
        except (OSError, ValueError) as exc:
            error = str(exc)
            break
    after = shutil.disk_usage(root).free
    return dict(snapshot=request, removed=removed, removed_logical_bytes=logical_bytes,
                free_before=before['disk_free_bytes'], free_after=after, error=error)
