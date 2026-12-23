from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.face_engine import FaceEngine, load_image_bgr_exif_safe
from scripts.media_meta import is_hidden_or_sidecar

DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_cache(cache_path: Path, names: list[str], embeddings: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        names=np.array(names, dtype=str),
        embeddings=embeddings.astype(np.float32),
    )


def enroll_from_directory(engine: FaceEngine, known_dir: Path, photo_exts: set[str]) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    embs: list[np.ndarray] = []

    for person_dir in sorted(known_dir.iterdir()):
        if not person_dir.is_dir() or is_hidden_or_sidecar(person_dir.name):
            continue
        person_name = person_dir.name.strip()
        person_embs: list[np.ndarray] = []
        for fpath in sorted(person_dir.iterdir()):
            if not fpath.is_file() or is_hidden_or_sidecar(fpath.name):
                continue
            if fpath.suffix.lower() not in photo_exts:
                continue
            frame = load_image_bgr_exif_safe(fpath, max_dim=engine.max_img_dim)
            if frame is None:
                continue
            faces = engine.detect_and_embed(frame, include_crop=False)
            if not faces:
                print(f"[WARN] No face detected in {fpath}")
                continue
            # Use the largest face for single-person reference folders
            best = max(faces, key=lambda fd: (fd.bbox[2] - fd.bbox[0]) * (fd.bbox[3] - fd.bbox[1]))
            person_embs.append(best.embedding)
            print(f"[OK] {person_name}: enrolled from {fpath.name} (score={best.score:.3f})")

        if person_embs:
            # Keep every reference embedding for robustness across angles/lighting
            for e in person_embs:
                names.append(person_name)
                embs.append(e)
            # Also add the L2-normalized centroid
            if len(person_embs) >= 2:
                centroid = np.mean(np.stack(person_embs, axis=0), axis=0)
                centroid /= np.linalg.norm(centroid)
                names.append(person_name)
                embs.append(centroid)

    if not embs:
        return [], np.empty((0, 512), dtype=np.float32)
    return names, np.stack(embs, axis=0).astype(np.float32)


def enroll_from_group_photo(
    engine: FaceEngine,
    photo_path: Path,
    ordered_names: list[str],
    known_dir: Path,
) -> tuple[list[str], np.ndarray]:
    """Enroll faces from a single group photo ordered strictly left-to-right."""
    import cv2

    frame = load_image_bgr_exif_safe(photo_path, max_dim=engine.max_img_dim)
    if frame is None:
        raise RuntimeError(f"Could not read image: {photo_path}")
    faces = engine.detect_and_embed(frame, include_crop=True)
    faces.sort(key=lambda fd: (fd.bbox[0] + fd.bbox[2]) * 0.5)
    if len(faces) != len(ordered_names):
        print(
            f"[WARN] Detected {len(faces)} faces in {photo_path.name} but got {len(ordered_names)} names."
        )
        if len(faces) < len(ordered_names):
            raise RuntimeError(
                f"Expected at least {len(ordered_names)} faces in {photo_path.name}, found {len(faces)}."
            )
        # Keep the N largest faces, then re-sort left-to-right
        faces = sorted(
            faces,
            key=lambda fd: (fd.bbox[2] - fd.bbox[0]) * (fd.bbox[3] - fd.bbox[1]),
            reverse=True,
        )[: len(ordered_names)]
        faces.sort(key=lambda fd: (fd.bbox[0] + fd.bbox[2]) * 0.5)

    names: list[str] = []
    embs: list[np.ndarray] = []
    for name, face in zip(ordered_names, faces):
        person_dir = known_dir / name
        person_dir.mkdir(parents=True, exist_ok=True)
        crop_out = person_dir / f"ref_{photo_path.stem}.jpg"
        cv2.imwrite(str(crop_out), face.crop_bgr)
        cx = (face.bbox[0] + face.bbox[2]) * 0.5
        print(
            f"[OK] {name}: center_x={cx:.1f} score={face.score:.3f} saved crop -> {crop_out}"
        )
        names.append(name)
        embs.append(face.embedding)
    return names, np.stack(embs, axis=0).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Enroll known faces into persistent embeddings cache.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--group-photo", type=Path, help="Optional single group photo with faces left-to-right.")
    parser.add_argument("--names", type=str, help="Comma-separated names left-to-right for --group-photo.")
    parser.add_argument("--known-dir", type=Path, help="Override known_faces directory.")
    parser.add_argument("--cache-out", type=Path, help="Override embeddings_cache.npz path.")
    parser.add_argument("--merge", action="store_true", help="Append to existing cache instead of replacing.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    known_dir = args.known_dir or Path(cfg["runtime"]["known_faces_dir"])
    cache_path = args.cache_out or (known_dir / "embeddings_cache.npz")
    photo_exts = {e.lower() for e in cfg["media_extensions"]["photo"]}
    engine = FaceEngine(cfg)

    if args.group_photo:
        if not args.names:
            parser.error("--names is required with --group-photo")
        ordered = [n.strip() for n in args.names.split(",") if n.strip()]
        new_names, new_embs = enroll_from_group_photo(engine, args.group_photo, ordered, known_dir)
    else:
        new_names, new_embs = enroll_from_directory(engine, known_dir, photo_exts)

    if args.merge and cache_path.exists() and len(new_names) > 0:
        old = np.load(cache_path, allow_pickle=False)
        old_names = [str(x) for x in old["names"].tolist()]
        old_embs = old["embeddings"].astype(np.float32)
        names = old_names + new_names
        embs = np.concatenate([old_embs, new_embs], axis=0)
    else:
        names, embs = new_names, new_embs

    if not names:
        print("[ERROR] No face embeddings enrolled.")
        return 1

    save_cache(cache_path, names, embs)
    unique = sorted(set(names))
    print(f"[DONE] Saved {len(names)} embeddings for {len(unique)} people ({', '.join(unique)}) -> {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
