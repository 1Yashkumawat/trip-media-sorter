from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finder_tags import write_finder_tags


def undo_manifest(manifest_path: Path, dry_run: bool = False) -> tuple[int, int]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    removed = 0
    restored_tags = 0
    out_root = Path(manifest["output_root"])
    paths = list(manifest.get("created_paths", [])) + list(manifest.get("created_smart_folders", []))

    for p_str in paths:
        p = Path(p_str)
        if p.is_symlink() or p.is_file():
            if not dry_run:
                try:
                    p.unlink()
                    removed += 1
                except OSError as e:
                    print(f"[WARN] Could not remove {p}: {e}")
            else:
                removed += 1

    # Remove empty directories created under out_root (deepest first)
    if not dry_run and out_root.exists():
        for dirpath, _dirnames, _filenames in os.walk(out_root, topdown=False):
            dp = Path(dirpath)
            try:
                if not any(dp.iterdir()):
                    dp.rmdir()
            except OSError:
                pass

    for entry in manifest.get("tag_backups", []):
        p = Path(entry["path"])
        prev = entry.get("previous_tags", [])
        if p.exists():
            if not dry_run:
                if write_finder_tags(p, prev):
                    restored_tags += 1
            else:
                restored_tags += 1

    return removed, restored_tags


def main() -> int:
    parser = argparse.ArgumentParser(description="Rollback a sort_trip.py --apply run via manifest.json.")
    parser.add_argument("manifest", type=Path, help="Path to manifest.json produced by sort_trip.py.")
    parser.add_argument("--dry-run", action="store_true", help="Show counts without deleting or restoring.")
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"[ERROR] Manifest not found: {args.manifest}")
        return 1

    removed, restored = undo_manifest(args.manifest, dry_run=args.dry_run)
    prefix = "[DRY-RUN]" if args.dry_run else "[DONE]"
    print(f"{prefix} Removed {removed} output files/symlinks; restored Finder tags on {restored} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
