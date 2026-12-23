from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.distance import cdist

# Exact FaceFusion arcface_112_v2 template (normalized 0..1)
ARCFACE_112_V2 = np.array(
    [
        [0.34191607, 0.46157411],
        [0.65653393, 0.45983393],
        [0.50022500, 0.64050536],
        [0.37097589, 0.82469196],
        [0.63151696, 0.82325089],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: np.ndarray  # [x1, y1, x2, y2] in working frame coords
    score: float
    landmarks_5: np.ndarray  # shape (5, 2)
    embedding: np.ndarray  # L2-normalized shape (512,)
    sharpness: float
    crop_bgr: np.ndarray  # 112x112 aligned crop for contact sheets/review


def load_image_bgr_exif_safe(path: Path, max_dim: int = 1600) -> Optional[np.ndarray]:
    """Load image applying EXIF orientation, returning BGR uint8 resized to max_dim."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
            return arr[:, :, ::-1].copy()
    except Exception:
        return None


def compute_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.40) -> list[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def _restrict_frame(frame: np.ndarray, max_size: int) -> tuple[np.ndarray, float, float]:
    h, w = frame.shape[:2]
    if h <= max_size and w <= max_size:
        return frame, 1.0, 1.0
    scale = min(max_size / float(w), max_size / float(h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, w / float(new_w), h / float(new_h)


def warp_face_arcface_112(frame_bgr: np.ndarray, landmarks_5: np.ndarray) -> Optional[np.ndarray]:
    target = ARCFACE_112_V2 * 112.0
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks_5.astype(np.float32),
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=100,
    )
    if matrix is None:
        return None
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (112, 112),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_AREA,
    )


def _laplacian_sharpness(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class FaceEngine:
    """Offline detector + ArcFace recognizer matching FaceFusion's exact ONNX preproc."""

    def __init__(self, config: dict[str, Any]) -> None:
        models_dir = Path(config["runtime"]["models_dir"])
        fcfg = config["face"]
        self.det_size = int(fcfg["detector_size"])
        self.score_thresh = float(fcfg["detector_score_threshold"])
        self.nms_iou = float(fcfg["nms_iou_threshold"])
        self.min_face_size = int(fcfg["min_face_size_px"])
        self.max_img_dim = int(fcfg["max_image_dim_for_detect"])
        self.ffmpeg_bin = config["runtime"]["ffmpeg"]
        providers = list(fcfg.get("onnx_providers") or ["CPUExecutionProvider"])

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.det_sess = ort.InferenceSession(
            str(models_dir / fcfg["detector_model"]), sess_options=opts, providers=providers
        )
        self.rec_sess = ort.InferenceSession(
            str(models_dir / fcfg["recognizer_model"]), sess_options=opts, providers=providers
        )
        self.det_input = self.det_sess.get_inputs()[0].name
        self.rec_input = self.rec_sess.get_inputs()[0].name

    def detect_and_embed(self, frame_bgr: np.ndarray, include_crop: bool = True) -> list[DetectedFace]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        temp, ratio_w, ratio_h = _restrict_frame(frame_bgr, self.det_size)
        padded = np.zeros((self.det_size, self.det_size, 3), dtype=np.float32)
        padded[: temp.shape[0], : temp.shape[1], :] = temp
        # Match FaceFusion: yoloface_8n expects BGR in [0, 1], CHW
        inp = np.expand_dims(padded.transpose(2, 0, 1), axis=0) / 255.0
        raw_out = self.det_sess.run(None, {self.det_input: inp})[0]
        preds = np.squeeze(raw_out).T  # (8400, 20)
        boxes_raw, scores_raw, lms_raw = np.split(preds, [4, 5], axis=1)
        scores_1d = scores_raw.ravel()
        keep_idx = np.where(scores_1d > self.score_thresh)[0]
        if keep_idx.size == 0:
            return []

        boxes_raw = boxes_raw[keep_idx]
        scores_1d = scores_1d[keep_idx]
        lms_raw = lms_raw[keep_idx].copy()

        boxes = np.stack(
            [
                (boxes_raw[:, 0] - boxes_raw[:, 2] / 2.0) * ratio_w,
                (boxes_raw[:, 1] - boxes_raw[:, 3] / 2.0) * ratio_h,
                (boxes_raw[:, 0] + boxes_raw[:, 2] / 2.0) * ratio_w,
                (boxes_raw[:, 1] + boxes_raw[:, 3] / 2.0) * ratio_h,
            ],
            axis=-1,
        )
        lms_raw[:, 0::3] *= ratio_w
        lms_raw[:, 1::3] *= ratio_h

        nms_keep = compute_nms(boxes, scores_1d, self.nms_iou)
        faces: list[DetectedFace] = []
        for idx in nms_keep:
            box = boxes[idx]
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            if min(bw, bh) < self.min_face_size:
                continue
            lm5 = lms_raw[idx].reshape(-1, 3)[:, :2]
            crop = warp_face_arcface_112(frame_bgr, lm5)
            if crop is None:
                continue
            # Match FaceFusion: ArcFace expects RGB in [-1, 1], CHW
            rec_in = crop.astype(np.float32) / 127.5 - 1.0
            rec_in = rec_in[:, :, ::-1].transpose(2, 0, 1)
            rec_in = np.expand_dims(rec_in, axis=0)
            emb = self.rec_sess.run(None, {self.rec_input: rec_in})[0].ravel().astype(np.float32)
            norm = float(np.linalg.norm(emb))
            if norm < 1e-8:
                continue
            emb = emb / norm
            faces.append(
                DetectedFace(
                    bbox=box,
                    score=float(scores_1d[idx]),
                    landmarks_5=lm5,
                    embedding=emb,
                    sharpness=_laplacian_sharpness(crop),
                    crop_bgr=crop if include_crop else np.empty((0, 0, 3), dtype=np.uint8),
                )
            )
        return faces

    def sample_video_frames(
        self,
        video_path: Path,
        duration_sec: Optional[float],
        interval_sec: float = 1.5,
        max_samples: int = 20,
        max_width: int = 1280,
    ) -> list[tuple[float, np.ndarray]]:
        """Extract upright JPEG-decoded BGR frames at evenly spaced timestamps via ffmpeg."""
        dur = duration_sec if (duration_sec and duration_sec > 0.2) else 3.0
        n_est = max(1, int(math.floor(dur / interval_sec)) + 1)
        if n_est > max_samples:
            timestamps = np.linspace(0.2, max(0.2, dur - 0.2), num=max_samples).tolist()
        elif dur <= 1.0:
            timestamps = [dur * 0.5]
        else:
            timestamps = np.arange(0.2, max(0.25, dur - 0.1), interval_sec).tolist()[:max_samples]

        frames: list[tuple[float, np.ndarray]] = []
        for ts in timestamps:
            cmd = [
                self.ffmpeg_bin,
                "-v",
                "error",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale='min({max_width},iw)':-2",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "3",
                "pipe:1",
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
                if proc.returncode != 0 or not proc.stdout:
                    continue
                arr = np.frombuffer(proc.stdout, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.size > 0:
                    frames.append((round(float(ts), 2), bgr))
            except Exception:
                continue
        return frames


def match_embedding(
    emb: np.ndarray,
    known_names: list[str],
    known_matrix: np.ndarray,
    threshold: float,
) -> tuple[Optional[str], float]:
    """Return (best_name_or_None, best_cosine_similarity)."""
    if len(known_names) == 0 or known_matrix.size == 0:
        return None, 0.0
    sims = known_matrix @ emb
    idx = int(np.argmax(sims))
    best = float(sims[idx])
    if best >= threshold:
        return known_names[idx], best
    return None, best


def dbscan_cosine(embeddings: np.ndarray, eps: float = 0.45, min_samples: int = 3) -> np.ndarray:
    """Simple exact cosine-distance DBSCAN using scipy (no scikit-learn required).

    Returns cluster labels array: -1 for noise, 0..K-1 for clusters.
    """
    n = embeddings.shape[0]
    if n == 0:
        return np.array([], dtype=np.int32)
    # Cosine distance = 1 - dot(u, v) for L2-normalized vectors
    dist = np.clip(1.0 - (embeddings @ embeddings.T), 0.0, 2.0)
    labels = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = np.where(dist[i] <= eps)[0].tolist()
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue
        labels[i] = cluster_id
        queue = list(neighbors)
        q_set = set(queue)
        pos = 0
        while pos < len(queue):
            j = queue[pos]
            pos += 1
            if not visited[j]:
                visited[j] = True
                j_neighbors = np.where(dist[j] <= eps)[0].tolist()
                if len(j_neighbors) >= min_samples:
                    for nb in j_neighbors:
                        if nb not in q_set:
                            q_set.add(nb)
                            queue.append(nb)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def load_known_faces_cache(cache_path: Path) -> tuple[list[str], np.ndarray]:
    if not cache_path.exists():
        return [], np.empty((0, 512), dtype=np.float32)
    data = np.load(cache_path, allow_pickle=False)
    names = [str(x) for x in data["names"].tolist()]
    embs = data["embeddings"].astype(np.float32)
    return names, embs


def save_contact_sheet(
    clusters: list[tuple[str, int, int, list[np.ndarray]]],
    output_path: Path,
    crops_per_row: int = 8,
    cell_size: int = 112,
) -> None:
    """Render a clean labeled contact sheet of face clusters.

    clusters: list of (label, face_count, media_count, list_of_bgr_crops)
    """
    if not clusters:
        return
    pad = 12
    label_w = 240
    row_h = cell_size + pad
    width = label_w + crops_per_row * (cell_size + 6) + pad
    height = pad + len(clusters) * row_h + pad

    canvas = Image.new("RGB", (width, height), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        font = ImageFont.load_default()
        small_font = font

    for r, (label, face_cnt, media_cnt, crops) in enumerate(clusters):
        y = pad + r * row_h
        draw.rectangle([pad, y, width - pad, y + cell_size], fill=(30, 33, 40))
        draw.text((pad + 12, y + 26), label, fill=(245, 247, 250), font=font)
        draw.text(
            (pad + 12, y + 56),
            f"{media_cnt} files | {face_cnt} faces",
            fill=(165, 175, 190),
            font=small_font,
        )
        for c, bgr in enumerate(crops[:crops_per_row]):
            if bgr is None or bgr.size == 0:
                continue
            rgb = bgr[:, :, ::-1]
            im = Image.fromarray(rgb).resize((cell_size, cell_size), Image.Resampling.BILINEAR)
            x = label_w + c * (cell_size + 6)
            canvas.paste(im, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=90)
