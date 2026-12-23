from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.face_engine import (
    FaceEngine,
    dbscan_cosine,
    load_image_bgr_exif_safe,
    load_known_faces_cache,
    match_embedding,
    save_contact_sheet,
)
from scripts.finder_tags import create_saved_search, merge_finder_tags
from scripts.media_meta import (
    MediaItem,
    detect_filesystem_type,
    is_symlink_friendly_fs,
    scan_media,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def unique_dest_path(target_dir: Path, filename: str, rel_hint: str = "") -> Path:
    candidate = target_dir / filename
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem = Path(filename).stem
    ext = Path(filename).suffix
    prefix = Path(rel_hint).parent.name.replace(" ", "_") if rel_hint else ""
    base = f"{stem}_{prefix}" if prefix and prefix != "." else stem
    candidate = target_dir / f"{base}{ext}"
    idx = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = target_dir / f"{base}_{idx}{ext}"
        idx += 1
    return candidate


def place_file(src: Path, dest: Path, mode: str) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(str(src), str(dest))
        return "symlink"
    if mode == "copy":
        shutil.copy2(str(src), str(dest))
        return "copy"
    return "none"


def build_tags_for_item(
    item: MediaItem,
    persons: list[str],
    cfg: dict[str, Any],
) -> list[tuple[str, int]]:
    scfg = cfg["sorting"]
    media_label = "Photo" if item.media_type == "photo" else "Video"
    tags: list[tuple[str, int]] = [
        (item.day_label, int(scfg.get("tag_day_color", 4))),
        (item.time_bucket, int(scfg.get("tag_time_color", 5))),
        (media_label, int(scfg.get("tag_media_color", 6))),
    ]
    for p in persons:
        tags.append((p, int(scfg.get("tag_person_color", 2))))
    if len(persons) >= int(scfg.get("group_only_min_people", 3)):
        tags.append(("Group", int(scfg.get("tag_person_color", 2))))
    return tags


def run_face_analysis(
    items: list[MediaItem],
    cfg: dict[str, Any],
    known_names: list[str],
    known_embs: np.ndarray,
    run_dir: Path,
    cluster_unknowns: bool = False,
    limit: Optional[int] = None,
    skip_videos: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run local detector + ArcFace over photos and sampled video frames."""
    engine = FaceEngine(cfg)
    fcfg = cfg["face"]
    threshold = float(fcfg["match_cosine_threshold"])
    interval_sec = float(fcfg["video_sample_interval_sec"])
    max_samples = int(fcfg["video_max_samples"])
    min_vid_hits = int(fcfg.get("video_min_frame_hits", 1))

    work_items = items[:limit] if limit else items
    results: dict[str, dict[str, Any]] = {}
    unknown_records: list[tuple[str, float, np.ndarray, np.ndarray]] = []  # (rel, sharp, emb, crop)
    t0 = time.time()

    total = len(work_items)
    for idx, item in enumerate(work_items, start=1):
        matched_scores: dict[str, float] = {}
        matched_hits: Counter[str] = Counter()
        total_faces = 0
        frames_checked = 0
        unknown_faces = 0

        if item.media_type == "photo":
            frame = load_image_bgr_exif_safe(Path(item.path), max_dim=engine.max_img_dim)
            if frame is not None:
                frames_checked = 1
                faces = engine.detect_and_embed(frame, include_crop=cluster_unknowns or len(known_names) == 0)
                total_faces = len(faces)
                for fd in faces:
                    name, sim = match_embedding(fd.embedding, known_names, known_embs, threshold)
                    if name:
                        matched_hits[name] += 1
                        matched_scores[name] = max(matched_scores.get(name, 0.0), sim)
                    else:
                        unknown_faces += 1
                        if cluster_unknowns:
                            unknown_records.append((item.rel_path, fd.sharpness, fd.embedding, fd.crop_bgr))
        elif not skip_videos:
            sampled = engine.sample_video_frames(
                Path(item.path),
                item.duration_sec,
                interval_sec=interval_sec,
                max_samples=max_samples,
            )
            frames_checked = len(sampled)
            for _ts, frame in sampled:
                faces = engine.detect_and_embed(frame, include_crop=cluster_unknowns or len(known_names) == 0)
                total_faces += len(faces)
                seen_this_frame: set[str] = set()
                for fd in faces:
                    name, sim = match_embedding(fd.embedding, known_names, known_embs, threshold)
                    if name:
                        matched_scores[name] = max(matched_scores.get(name, 0.0), sim)
                        if name not in seen_this_frame:
                            seen_this_frame.add(name)
                            matched_hits[name] += 1
                    else:
                        unknown_faces += 1
                        if cluster_unknowns and unknown_faces <= 6:
                            unknown_records.append((item.rel_path, fd.sharpness, fd.embedding, fd.crop_bgr))

        if item.media_type == "video":
            persons = sorted(p for p, cnt in matched_hits.items() if cnt >= min_vid_hits)
        else:
            persons = sorted(matched_hits.keys())

        results[item.rel_path] = {
            "persons": persons,
            "scores": {p: round(matched_scores[p], 3) for p in persons},
            "hits": {p: int(matched_hits[p]) for p in persons},
            "total_faces": total_faces,
            "unknown_faces": unknown_faces,
            "frames_checked": frames_checked,
        }

        if idx % 25 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"[FACE] {idx}/{total} processed ({elapsed:.1f}s)", flush=True)

    cluster_info: dict[str, Any] = {"unknown_face_count": len(unknown_records), "clusters": []}
    if cluster_unknowns and unknown_records:
        embs = np.stack([r[2] for r in unknown_records], axis=0)
        labels = dbscan_cosine(
            embs,
            eps=float(fcfg["cluster_cosine_distance"]),
            min_samples=int(fcfg["cluster_min_samples"]),
        )
        grouped: dict[int, list[tuple[str, float, np.ndarray, np.ndarray]]] = defaultdict(list)
        for lbl, rec in zip(labels.tolist(), unknown_records):
            if lbl >= 0:
                grouped[lbl].append(rec)

        sorted_groups = sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True)
        sheet_rows: list[tuple[str, int, int, list[np.ndarray]]] = []
        for rank, (lbl, recs) in enumerate(sorted_groups[:20], start=1):
            label_name = f"Cluster_{rank:02d}"
            media_files = sorted({r[0] for r in recs})
            top_crops = [r[3] for r in sorted(recs, key=lambda x: x[1], reverse=True)[:8]]
            sheet_rows.append((label_name, len(recs), len(media_files), top_crops))
            cluster_info["clusters"].append(
                {
                    "label": label_name,
                    "face_count": len(recs),
                    "media_count": len(media_files),
                    "sample_files": media_files[:10],
                }
            )
            # Attach cluster label into per-file record for review CSV
            for mf in media_files:
                results[mf].setdefault("unknown_clusters", []).append(label_name)

        if sheet_rows:
            sheet_path = run_dir / "unknown_clusters_sheet.jpg"
            save_contact_sheet(sheet_rows, sheet_path)
            cluster_info["contact_sheet"] = str(sheet_path)
            print(f"[CLUSTERS] Saved {len(sheet_rows)} unknown clusters -> {sheet_path}")

    return results, cluster_info


def write_summary_csv(
    csv_path: Path,
    items: list[MediaItem],
    face_results: dict[str, dict[str, Any]],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rel_path",
        "filename",
        "source_folder",
        "media_type",
        "day_label",
        "local_date",
        "local_iso",
        "hour",
        "time_bucket",
        "date_source",
        "needs_date_review",
        "possible_export",
        "duration_sec",
        "persons",
        "person_scores",
        "unknown_faces",
        "unknown_clusters",
        "frames_checked",
        "camera_model",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            fr = face_results.get(item.rel_path, {})
            writer.writerow(
                {
                    "rel_path": item.rel_path,
                    "filename": item.filename,
                    "source_folder": item.source_folder,
                    "media_type": item.media_type,
                    "day_label": item.day_label,
                    "local_date": item.local_date,
                    "local_iso": item.local_iso,
                    "hour": item.hour,
                    "time_bucket": item.time_bucket,
                    "date_source": item.date_source,
                    "needs_date_review": item.needs_date_review,
                    "possible_export": item.possible_export,
                    "duration_sec": item.duration_sec if item.duration_sec is not None else "",
                    "persons": ", ".join(fr.get("persons", [])),
                    "person_scores": json.dumps(fr.get("scores", {})),
                    "unknown_faces": fr.get("unknown_faces", ""),
                    "unknown_clusters": ", ".join(fr.get("unknown_clusters", [])),
                    "frames_checked": fr.get("frames_checked", ""),
                    "camera_model": item.camera_model,
                }
            )


def apply_sorting(
    items: list[MediaItem],
    face_results: dict[str, dict[str, Any]],
    src_root: Path,
    out_root: Path,
    mode: str,
    apply_tags: bool,
    cfg: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    out_fs = detect_filesystem_type(out_root)
    if mode == "symlink" and not is_symlink_friendly_fs(out_fs):
        raise RuntimeError(
            f"Output path {out_root} is on '{out_fs}', which does not safely support POSIX symlinks. "
            f"Use an APFS path (e.g. {cfg['sorting']['default_output_parent']}/...) or pass --mode copy / --mode tags-only."
        )

    created_links_or_copies: list[str] = []
    tag_backups: list[dict[str, Any]] = []
    created_searches: list[str] = []
    all_tags_seen: set[str] = set()

    flat_mode = bool(cfg["sorting"].get("flat_person_folders", False))
    group_only_count = int(cfg["sorting"].get("group_only_min_people", 3))

    for item in items:
        src_path = Path(item.path)
        fr = face_results.get(item.rel_path, {})
        persons: list[str] = list(fr.get("persons", []))
        media_dir = "Photos" if item.media_type == "photo" else "Videos"

        if mode in {"symlink", "copy"}:
            if flat_mode:
                # Clean flat layout: Alice/, Bob/, Carol/, Group/ (all 3), Other/ -> Photos/ & Videos/
                if persons:
                    if len(persons) >= group_only_count:
                        g_dest = unique_dest_path(out_root / "Group" / media_dir, item.filename, item.rel_path)
                        place_file(src_path, g_dest, mode)
                        created_links_or_copies.append(str(g_dest))
                    else:
                        for p in persons:
                            p_dest = unique_dest_path(out_root / p / media_dir, item.filename, item.rel_path)
                            place_file(src_path, p_dest, mode)
                            created_links_or_copies.append(str(p_dest))
                else:
                    o_dest = unique_dest_path(out_root / "Other" / media_dir, item.filename, item.rel_path)
                    place_file(src_path, o_dest, mode)
                    created_links_or_copies.append(str(o_dest))
            else:
                # Full nested layout: 01_By_Day/Day_N/<Time>/<Photos|Videos>/ + 02_By_Person/<Name>/<Photos|Videos>/
                day_dir = out_root / "01_By_Day" / item.day_label / item.time_bucket / media_dir
                dest = unique_dest_path(day_dir, item.filename, item.rel_path)
                place_file(src_path, dest, mode)
                created_links_or_copies.append(str(dest))

                if persons:
                    if len(persons) >= group_only_count:
                        g_dir = out_root / "02_By_Person" / "Group" / media_dir
                        g_dest = unique_dest_path(g_dir, item.filename, item.rel_path)
                        place_file(src_path, g_dest, mode)
                        created_links_or_copies.append(str(g_dest))
                    else:
                        for p in persons:
                            p_dir = out_root / "02_By_Person" / p / media_dir
                            p_dest = unique_dest_path(p_dir, item.filename, item.rel_path)
                            place_file(src_path, p_dest, mode)
                            created_links_or_copies.append(str(p_dest))
                else:
                    bucket = "Needs_Review" if fr.get("unknown_faces", 0) > 0 else "No_Face_Detected"
                    u_dir = out_root / "02_By_Person" / bucket / media_dir
                    u_dest = unique_dest_path(u_dir, item.filename, item.rel_path)
                    place_file(src_path, u_dest, mode)
                    created_links_or_copies.append(str(u_dest))

        if apply_tags:
            tags = build_tags_for_item(item, persons, cfg)
            prev, updated = merge_finder_tags(src_path, tags)
            if updated != prev:
                tag_backups.append({"path": str(src_path), "previous_tags": prev})
            for t_name, _ in tags:
                all_tags_seen.add(t_name)

    if apply_tags and mode in {"symlink", "copy", "tags-only"} and not flat_mode:
        smart_root = out_root / "03_Finder_Smart_Folders"
        for t_name in sorted(all_tags_seen):
            ss_path = smart_root / f"{t_name}.savedSearch"
            create_saved_search(ss_path, t_name, src_root)
            created_searches.append(str(ss_path))

    manifest = {
        "created_at": datetime.now().isoformat(),
        "source_root": str(src_root),
        "output_root": str(out_root),
        "mode": mode,
        "apply_tags": apply_tags,
        "created_paths": created_links_or_copies,
        "created_smart_folders": created_searches,
        "tag_backups": tag_backups,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def print_summary(
    items: list[MediaItem],
    face_results: dict[str, dict[str, Any]],
    cluster_info: dict[str, Any],
) -> None:
    by_day = Counter(i.day_label for i in items)
    by_day_bucket = Counter((i.day_label, i.time_bucket, i.media_type) for i in items)
    by_person = Counter()
    group_shots = 0
    no_known = 0
    for i in items:
        fr = face_results.get(i.rel_path, {})
        ps = fr.get("persons", [])
        if len(ps) >= 2:
            group_shots += 1
        if not ps:
            no_known += 1
        for p in ps:
            by_person[p] += 1

    print("\n=== SUMMARY ===")
    print(f"Total media files: {len(items)} ({sum(i.size_bytes for i in items)/(1024**3):.2f} GB)")
    print(f"By Day: {dict(sorted(by_day.items()))}")
    print("Breakdown (Day / Time / Type):")
    for (d, b, m), cnt in sorted(by_day_bucket.items()):
        print(f"  {d} / {b:9s} / {m:5s}: {cnt}")
    print(f"Needs date review: {sum(1 for i in items if i.needs_date_review)}")
    print(f"Possible exports/WhatsApp: {sum(1 for i in items if i.possible_export)}")
    if face_results:
        print(f"By Person: {dict(sorted(by_person.items()))}")
        print(f"Group shots (2+ people): {group_shots}")
        print(f"No known person matched: {no_known}")
    if cluster_info.get("clusters"):
        print(f"Unknown clusters found: {len(cluster_info['clusters'])} ({cluster_info.get('contact_sheet')})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sort trip photos & videos by Day, Time of Day, and Person.")
    parser.add_argument("--src", type=Path, required=True, help="Source trip folder.")
    parser.add_argument("--out", type=Path, help="Output sorted folder.")
    parser.add_argument("--trip", type=str, help="Trip run name (defaults to source folder name).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--start-date", type=str, help="Explicit Day_1 date YYYY-MM-DD.")
    parser.add_argument("--mode", choices=["symlink", "copy", "tags-only"], help="Output mode.")
    parser.add_argument("--no-tags", action="store_true", help="Do not apply macOS Finder Tags.")
    parser.add_argument("--skip-faces", action="store_true", help="Metadata/date sorting only.")
    parser.add_argument("--skip-videos", action="store_true", help="Skip face scanning on videos (faster preview).")
    parser.add_argument("--cluster-unknowns", action="store_true", help="Cluster unknown faces & save contact sheet.")
    parser.add_argument("--limit", type=int, help="Limit face scan to first N items (smoke test).")
    parser.add_argument("--exclude", action="append", default=[], help="Relative filename(s) to exclude (e.g. ref photo).")
    parser.add_argument("--apply", action="store_true", help="Apply sorting & tags (default is --dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Preview only; write CSV + JSON report.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    src_root = args.src.expanduser().resolve()
    if not src_root.exists() or not src_root.is_dir():
        print(f"[ERROR] Source folder not found: {src_root}")
        return 1

    trip_name = args.trip or src_root.name.replace(" ", "_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["runtime"]["runs_dir"]) / f"{trip_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    out_root = (
        args.out.expanduser().resolve()
        if args.out
        else Path(cfg["sorting"]["default_output_parent"]) / f"{trip_name}_Sorted"
    )
    mode = args.mode or cfg["sorting"]["default_mode"]
    apply_tags = bool(cfg["sorting"]["apply_finder_tags"]) and not args.no_tags
    is_dry_run = not args.apply or args.dry_run

    print(f"[SCAN] {src_root} (fs={detect_filesystem_type(src_root)})")
    items = scan_media(src_root, cfg, start_date=args.start_date)
    if args.exclude:
        excl = set(args.exclude)
        items = [i for i in items if i.rel_path not in excl and i.filename not in excl]

    face_results: dict[str, dict[str, Any]] = {}
    cluster_info: dict[str, Any] = {}
    if not args.skip_faces:
        cache_path = Path(cfg["runtime"]["known_faces_dir"]) / "embeddings_cache.npz"
        known_names, known_embs = load_known_faces_cache(cache_path)
        print(f"[FACES] Loaded {len(known_names)} known embeddings ({sorted(set(known_names))})")
        face_results, cluster_info = run_face_analysis(
            items,
            cfg,
            known_names,
            known_embs,
            run_dir,
            cluster_unknowns=args.cluster_unknowns,
            limit=args.limit,
            skip_videos=args.skip_videos,
        )

    csv_path = run_dir / "summary_report.csv"
    write_summary_csv(csv_path, items, face_results)
    report_json = run_dir / "report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_root": str(src_root),
                "output_root": str(out_root),
                "mode": mode,
                "dry_run": is_dry_run,
                "item_count": len(items),
                "cluster_info": cluster_info,
                "items": [i.to_dict() for i in items],
                "face_results": face_results,
            },
            f,
            indent=2,
        )

    print_summary(items, face_results, cluster_info)
    print(f"\n[REPORT] CSV:  {csv_path}")
    print(f"[REPORT] JSON: {report_json}")

    if is_dry_run:
        print(f"[DRY-RUN] No files moved, copied, symlinked, or tagged. Re-run with --apply to write to {out_root}")
        return 0

    manifest_path = run_dir / "manifest.json"
    manifest = apply_sorting(
        items,
        face_results,
        src_root,
        out_root,
        mode,
        apply_tags,
        cfg,
        manifest_path,
    )
    print(
        f"[APPLIED] Created {len(manifest['created_paths'])} entries, "
        f"{len(manifest['created_smart_folders'])} smart folders, "
        f"tagged {len(manifest['tag_backups'])} files -> {out_root}"
    )
    print(f"[UNDO] Manifest saved: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
