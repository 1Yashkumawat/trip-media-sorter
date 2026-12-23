from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.face_engine import FaceEngine, load_image_bgr_exif_safe


def extract_torso_crop(frame_bgr: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
    """Crop the shirt/jacket torso region strictly beneath a detected head bbox."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 20 or bh < 20:
        return None
    cx = 0.5 * (x1 + x2)
    tx1 = max(0, int(cx - bw * 1.15))
    tx2 = min(w_img, int(cx + bw * 1.15))
    ty1 = max(0, int(y2 + bh * 0.25))
    ty2 = min(h_img, int(y2 + bh * 2.10))
    if tx2 - tx1 < 24 or ty2 - ty1 < 24:
        return None
    return frame_bgr[ty1:ty2, tx1:tx2]


def torso_color_signature(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute normalized HSV (Hue-Sat) + Lab (a-b-L) color histogram for outfit matching."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Use upper/center region to reduce edge background noise
    ch, cw = hsv.shape[:2]
    y0, y1 = int(ch * 0.12), int(ch * 0.88)
    x0, x1 = int(cw * 0.15), int(cw * 0.85)
    core_hsv = hsv[y0:y1, x0:x1]
    core_bgr = crop_bgr[y0:y1, x0:x1]
    if core_hsv.size == 0:
        core_hsv = hsv
        core_bgr = crop_bgr

    hs_hist = cv2.calcHist([core_hsv], [0, 1], None, [18, 12], [0, 180, 0, 256]).ravel()
    hs_hist = hs_hist.astype(np.float32)
    s_hs = float(hs_hist.sum())
    if s_hs > 0:
        hs_hist /= s_hs

    lab = cv2.cvtColor(core_bgr, cv2.COLOR_BGR2LAB)
    l_hist = cv2.calcHist([lab], [0], None, [16], [0, 256]).ravel().astype(np.float32)
    s_l = float(l_hist.sum())
    if s_l > 0:
        l_hist /= s_l

    ab_hist = cv2.calcHist([lab], [1, 2], None, [12, 12], [64, 192, 64, 192]).ravel().astype(np.float32)
    s_ab = float(ab_hist.sum())
    if s_ab > 0:
        ab_hist /= s_ab

    # Weighted concatenation emphasizing chromaticity (shirt stripes/color) + brightness (black/cream/grey)
    feat = np.concatenate([hs_hist * 0.45, ab_hist * 0.35, l_hist * 0.20])
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-8 else feat


def histogram_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.dot(sig_a, sig_b))


def parse_dt(iso_str: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(iso_str)
    except Exception:
        return None


def build_outfit_anchors(
    items: list[dict[str, Any]],
    face_results: dict[str, dict[str, Any]],
    engine: FaceEngine,
    max_per_person_day: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    """Build same-day torso color anchors from high-confidence solo photo/video matches."""
    # Sort high-confidence matches first per (day_label, person)
    candidates: dict[tuple[str, str], list[tuple[float, dict[str, Any]]]] = {}
    for item in items:
        rel = item["rel_path"]
        fr = face_results.get(rel, {})
        persons = fr.get("persons", [])
        scores = fr.get("scores", {})
        if len(persons) != 1 or item["media_type"] != "photo":
            continue
        p = persons[0]
        sc = float(scores.get(p, 0.0))
        if sc >= 0.62:
            candidates.setdefault((item["day_label"], p), []).append((sc, item))

    anchors: dict[str, list[dict[str, Any]]] = {}
    for (day, person), lst in sorted(candidates.items()):
        lst.sort(key=lambda x: x[0], reverse=True)
        for sc, item in lst[:max_per_person_day]:
            dt = parse_dt(item["local_iso"])
            if not dt:
                continue
            im = load_image_bgr_exif_safe(Path(item["path"]), max_dim=engine.max_img_dim)
            if im is None:
                continue
            faces = engine.detect_and_embed(im, include_crop=False)
            if len(faces) != 1:
                continue
            torso = extract_torso_crop(im, faces[0].bbox)
            if torso is None:
                continue
            sig = torso_color_signature(torso)
            anchors.setdefault(day, []).append(
                {
                    "person": person,
                    "dt": dt,
                    "rel": item["rel_path"],
                    "sig": sig,
                    "score": sc,
                }
            )
    return anchors


def match_outfit_candidates(
    items: list[dict[str, Any]],
    face_results: dict[str, dict[str, Any]],
    anchors_by_day: dict[str, list[dict[str, Any]]],
    engine: FaceEngine,
    max_time_diff_min: float = 210.0,
    min_sim: float = 0.72,
    min_margin: float = 0.16,
    out_sheet: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Suggest outfit-based person matches for unmatched files that DO contain a face bbox."""
    proposals: list[dict[str, Any]] = []
    sheet_items: list[tuple[str, str, str, np.ndarray]] = []

    for item in items:
        rel = item["rel_path"]
        fr = face_results.get(rel, {})
        if fr.get("persons"):
            continue
        if fr.get("unknown_faces", 0) <= 0:
            continue
        day = item["day_label"]
        day_anchors = anchors_by_day.get(day, [])
        if not day_anchors:
            continue
        dt = parse_dt(item["local_iso"])
        if not dt:
            continue

        # Only consider anchors within same time window (same session/outfit!)
        nearby = [
            a for a in day_anchors if abs((dt - a["dt"]).total_seconds()) / 60.0 <= max_time_diff_min
        ]
        if not nearby:
            continue

        # Read representative frame
        frame = None
        if item["media_type"] == "photo":
            frame = load_image_bgr_exif_safe(Path(item["path"]), max_dim=1200)
        else:
            sampled = engine.sample_video_frames(
                Path(item["path"]), item.get("duration_sec"), interval_sec=2.0, max_samples=5, max_width=960
            )
            for _ts, fr_img in sampled:
                fs = engine.detect_and_embed(fr_img, include_crop=False)
                if len(fs) == 1:
                    frame = fr_img
                    break
        if frame is None:
            continue

        faces = engine.detect_and_embed(frame, include_crop=False)
        if len(faces) != 1:
            continue
        torso = extract_torso_crop(frame, faces[0].bbox)
        if torso is None:
            continue
        sig = torso_color_signature(torso)

        best_by_person: dict[str, tuple[float, str]] = {}
        for a in nearby:
            sim = histogram_similarity(sig, a["sig"])
            p = a["person"]
            if p not in best_by_person or sim > best_by_person[p][0]:
                best_by_person[p] = (sim, a["rel"])

        if not best_by_person:
            continue
        ranked = sorted(best_by_person.items(), key=lambda kv: kv[1][0], reverse=True)
        top_p, (top_sim, top_ref) = ranked[0]
        second_sim = ranked[1][1][0] if len(ranked) >= 2 else 0.0
        margin = top_sim - second_sim

        if top_sim >= min_sim and margin >= min_margin:
            proposals.append(
                {
                    "rel_path": rel,
                    "filename": item["filename"],
                    "person": top_p,
                    "similarity": round(top_sim, 3),
                    "margin": round(margin, 3),
                    "anchor_rel": top_ref,
                    "media_type": item["media_type"],
                }
            )
            sheet_items.append((item["filename"], f"{top_p} ({top_sim:.2f}, +{margin:.2f})", Path(top_ref).name, frame))

    if out_sheet and sheet_items:
        cols = 5
        cell_w, cell_h = 260, 220
        shown = sheet_items[:40]
        rows_n = (len(shown) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cell_w, rows_n * cell_h), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
        except Exception:
            font = ImageFont.load_default()
        for i, (fn, label, ref_fn, bgr) in enumerate(shown):
            r, c = divmod(i, cols)
            x, y = c * cell_w, r * cell_h
            im = Image.fromarray(bgr[:, :, ::-1])
            im.thumbnail((cell_w - 12, cell_h - 48))
            canvas.paste(im, (x + (cell_w - im.width) // 2, y + 6))
            draw.text((x + 6, y + cell_h - 38), f"{fn} -> {label}", fill=(245, 247, 250), font=font)
            draw.text((x + 6, y + cell_h - 21), f"ref: {ref_fn}", fill=(160, 210, 170), font=font)
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_sheet, quality=88)

    return proposals
