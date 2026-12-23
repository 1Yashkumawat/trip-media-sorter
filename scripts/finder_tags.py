from __future__ import annotations

import os
import plistlib
import subprocess
from pathlib import Path

FINDER_TAGS_ATTR = "com.apple.metadata:_kMDItemUserTags"
XATTR_BIN = "/usr/bin/xattr"


def read_finder_tags(path: Path) -> list[str]:
    """Return existing raw Finder tag entries (e.g. ['Day_1\\n4', 'Yash\\n2'])."""
    if not os.path.exists(XATTR_BIN):
        return []
    try:
        proc = subprocess.run(
            [XATTR_BIN, "-px", FINDER_TAGS_ATTR, str(path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        hex_str = "".join(proc.stdout.split())
        data = plistlib.loads(bytes.fromhex(hex_str))
        if isinstance(data, list):
            return [str(x) for x in data]
    except Exception:
        return []
    return []


def write_finder_tags(path: Path, raw_tags: list[str]) -> bool:
    """Replace com.apple.metadata:_kMDItemUserTags on a macOS file or symlink."""
    if not os.path.exists(XATTR_BIN):
        return False
    try:
        if not raw_tags:
            subprocess.run(
                [XATTR_BIN, "-d", FINDER_TAGS_ATTR, str(path)],
                capture_output=True,
                timeout=5,
                check=False,
            )
            return True
        bplist = plistlib.dumps(raw_tags, fmt=plistlib.FMT_BINARY)
        proc = subprocess.run(
            [XATTR_BIN, "-wx", FINDER_TAGS_ATTR, bplist.hex(), str(path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def merge_finder_tags(path: Path, new_tags: list[tuple[str, int]]) -> tuple[list[str], list[str]]:
    """Merge (tag_name, color_index) into existing Finder tags.

    Returns (previous_raw_tags, updated_raw_tags) so undo_sort.py can restore exact prior state.
    """
    previous = read_finder_tags(path)
    existing_names = {entry.split("\n", 1)[0] for entry in previous}
    updated = list(previous)
    for name, color in new_tags:
        clean = name.strip()
        if not clean or clean in existing_names:
            continue
        existing_names.add(clean)
        updated.append(f"{clean}\n{int(color)}")
    if updated != previous:
        write_finder_tags(path, updated)
    return previous, updated


def create_saved_search(dest_path: Path, tag_name: str, scope_dir: Path) -> None:
    """Create a native macOS Finder Smart Folder (.savedSearch) filtering by Finder tag."""
    query = f'kMDItemUserTags == "{tag_name}"cd'
    payload = {
        "CompatibleVersion": 1,
        "RawQuery": query,
        "RawQueryDict": {
            "FinderFilesOnly": True,
            "RawQuery": query,
            "SearchScopes": [str(scope_dir)],
            "UserFilesOnly": True,
        },
        "SearchCriteria": {
            "CurrentFolderPath": [str(scope_dir)],
            "FXScopeArrayOfPaths": [str(scope_dir)],
        },
        "SuggestedAttributes": [],
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "wb") as f:
        plistlib.dump(payload, f, fmt=plistlib.FMT_XML)
