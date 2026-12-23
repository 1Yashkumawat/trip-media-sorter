from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from PIL import Image, ExifTags

SKIP_NAMES = {".DS_Store", "Thumbs.db", ".localized"}
UUID_PATTERN = re.compile(
    r"^(?:copy_)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)


@dataclass
class MediaItem:
    path: str
    rel_path: str
    filename: str
    source_folder: str
    media_type: str  # "photo" or "video"
    ext: str
    size_bytes: int
    local_iso: str
    local_date: str
    hour: int
    time_bucket: str
    day_label: str
    date_source: str
    needs_date_review: bool
    possible_export: bool
    duration_sec: Optional[float] = None
    camera_make: str = ""
    camera_model: str = ""
    location_iso6709: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_hidden_or_sidecar(filename: str) -> bool:
    return (
        not filename
        or filename.startswith("._")
        or filename.startswith(".")
        or filename in SKIP_NAMES
    )


def classify_extension(path: Path, photo_exts: set[str], video_exts: set[str]) -> Optional[str]:
    ext = path.suffix.lower()
    if ext in photo_exts:
        return "photo"
    if ext in video_exts:
        return "video"
    return None


def get_time_bucket(hour: int, buckets: dict[str, list[int]]) -> str:
    """Map hour (0-23) to bucket name; supports wrap-around ranges like [20, 5]."""
    for name, bounds in buckets.items():
        start, end = int(bounds[0]), int(bounds[1])
        if start < end:
            if start <= hour < end:
                return name
        else:
            if hour >= start or hour < end:
                return name
    return "Other"


def parse_exif_datetime(date_str: str, offset_str: Optional[str], tz: ZoneInfo) -> Optional[datetime]:
    if not date_str:
        return None
    cleaned = date_str.strip()[:19]
    try:
        dt = datetime.strptime(cleaned, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if offset_str:
        m = re.match(r"^([+-])(\d{2}):?(\d{2})$", offset_str.strip())
        if m:
            sign = 1 if m.group(1) == "+" else -1
            mins = sign * (int(m.group(2)) * 60 + int(m.group(3)))
            src_tz = timezone(timedelta(minutes=mins))
            return dt.replace(tzinfo=src_tz).astimezone(tz)
    return dt.replace(tzinfo=tz)


def parse_iso_datetime(value: str, tz: ZoneInfo) -> Optional[datetime]:
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Normalize +0530 -> +05:30 for older parsers (harmless in 3.12 too).
    m = re.match(r"^(.*[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?)([+-]\d{2})(\d{2})$", s)
    if m:
        s = f"{m.group(1)}{m.group(2)}:{m.group(3)}"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _read_photo_exif(path: Path, tz: ZoneInfo) -> tuple[Optional[datetime], str, str, str]:
    """Return (local_dt, date_source, make, model)."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            if not ex:
                return None, "", "", ""
            ex_ifd = ex.get_ifd(0x8769)
            make = str(ex.get(271) or "").strip()
            model = str(ex.get(272) or "").strip()
            candidates = [
                (ex_ifd.get(36867), ex_ifd.get(36881), "exif_original"),
                (ex_ifd.get(36868), ex_ifd.get(36882), "exif_digitized"),
                (ex.get(306), ex_ifd.get(36880), "exif_datetime"),
            ]
            for d_raw, off_raw, src_name in candidates:
                if d_raw:
                    dt = parse_exif_datetime(str(d_raw), str(off_raw) if off_raw else None, tz)
                    if dt:
                        return dt, src_name, make, model
            return None, "", make, model
    except Exception:
        return None, "", "", ""


def _read_video_ffprobe(
    path: Path, ffprobe_bin: str, tz: ZoneInfo
) -> tuple[Optional[datetime], str, Optional[float], str, str, str]:
    """Return (local_dt, date_source, duration_sec, make, model, location_iso6709)."""
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration:format_tags:stream_tags",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, "", None, "", "", ""
        data = json.loads(proc.stdout)
    except Exception:
        return None, "", None, "", "", ""

    fmt = data.get("format") or {}
    tags: dict[str, str] = {}
    for k, v in (fmt.get("tags") or {}).items():
        tags[k.lower()] = str(v)
    for stream in data.get("streams") or []:
        for k, v in (stream.get("tags") or {}).items():
            tags.setdefault(k.lower(), str(v))

    duration = None
    try:
        if fmt.get("duration") is not None:
            duration = round(float(fmt["duration"]), 2)
    except ValueError:
        duration = None

    make = tags.get("com.apple.quicktime.make", "").strip()
    model = tags.get("com.apple.quicktime.model", "").strip()
    loc = tags.get("com.apple.quicktime.location.iso6709", "").strip()

    dt = None
    src_name = ""
    qt_local = tags.get("com.apple.quicktime.creationdate")
    if qt_local:
        dt = parse_iso_datetime(qt_local, tz)
        if dt:
            src_name = "quicktime_creationdate"
    if dt is None and tags.get("creation_time"):
        dt = parse_iso_datetime(tags["creation_time"], tz)
        if dt:
            src_name = "ffprobe_creation_time"
    return dt, src_name, duration, make, model, loc


def _read_mdls_date(path: Path, tz: ZoneInfo) -> Optional[datetime]:
    mdls = "/usr/bin/mdls"
    if not os.path.exists(mdls):
        return None
    try:
        proc = subprocess.run(
            [mdls, "-raw", "-name", "kMDItemContentCreationDate", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        val = (proc.stdout or "").strip()
        if proc.returncode == 0 and val and val != "(null)":
            # Example: "2026-12-18 04:22:32 +0000"
            return parse_iso_datetime(val, tz)
    except Exception:
        return None
    return None


def effective_trip_date(local_date_str: str, hour: int, rollover_hour: int = 5) -> datetime.date:
    """Return trip calendar date, rolling 00:00..rollover_hour-1 back to previous day."""
    d = datetime.strptime(local_date_str, "%Y-%m-%d").date()
    if rollover_hour > 0 and hour < rollover_hour:
        return d - timedelta(days=1)
    return d


def assign_day_labels(
    items: list[MediaItem],
    start_date: Optional[str] = None,
    rollover_hour: int = 5,
) -> None:
    """Assign Day_1, Day_2, ... from start_date or oldest reliable capture date."""
    if not items:
        return
    if start_date:
        anchor = datetime.strptime(start_date, "%Y-%m-%d").date()
    else:
        reliable = [
            effective_trip_date(i.local_date, i.hour, rollover_hour)
            for i in items
            if not i.needs_date_review
        ]
        pool = reliable or [
            effective_trip_date(i.local_date, i.hour, rollover_hour) for i in items
        ]
        anchor = min(pool)

    for item in items:
        d = effective_trip_date(item.local_date, item.hour, rollover_hour)
        delta = (d - anchor).days + 1
        item.day_label = f"Day_{delta}" if delta >= 1 else f"Pre_Day_{abs(delta - 1)}"


def scan_media(
    source_root: Path,
    config: dict[str, Any],
    start_date: Optional[str] = None,
) -> list[MediaItem]:
    tz = ZoneInfo(config["timezone"])
    buckets = config["time_buckets"]
    photo_exts = {e.lower() for e in config["media_extensions"]["photo"]}
    video_exts = {e.lower() for e in config["media_extensions"]["video"]}
    ffprobe_bin = config["runtime"]["ffprobe"]

    items: list[MediaItem] = []
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(d for d in dirnames if not is_hidden_or_sidecar(d))
        for fname in sorted(filenames):
            if is_hidden_or_sidecar(fname):
                continue
            fpath = Path(dirpath) / fname
            media_type = classify_extension(fpath, photo_exts, video_exts)
            if not media_type:
                continue
            try:
                st = fpath.stat()
            except OSError:
                continue
            if st.st_size == 0:
                continue

            rel = str(fpath.relative_to(source_root))
            src_folder = str(Path(rel).parent)
            if src_folder == ".":
                src_folder = "(root)"

            duration = None
            loc = ""
            if media_type == "photo":
                dt, date_src, make, model = _read_photo_exif(fpath, tz)
            else:
                dt, date_src, duration, make, model, loc = _read_video_ffprobe(
                    fpath, ffprobe_bin, tz
                )

            if dt is None:
                dt = _read_mdls_date(fpath, tz)
                if dt is not None:
                    date_src = "mdls"
            if dt is None:
                dt = datetime.fromtimestamp(st.st_mtime, tz=tz)
                date_src = "file_mtime"

            needs_date_review = date_src in {"file_mtime", "mdls"}
            possible_export = bool(UUID_PATTERN.match(fname)) and not make and not model
            if media_type == "photo" and not make and not model and date_src in {"file_mtime", "mdls"}:
                possible_export = True

            items.append(
                MediaItem(
                    path=str(fpath),
                    rel_path=rel,
                    filename=fname,
                    source_folder=src_folder,
                    media_type=media_type,
                    ext=fpath.suffix.lower(),
                    size_bytes=st.st_size,
                    local_iso=dt.isoformat(),
                    local_date=dt.strftime("%Y-%m-%d"),
                    hour=dt.hour,
                    time_bucket=get_time_bucket(dt.hour, buckets),
                    day_label="",
                    date_source=date_src,
                    needs_date_review=needs_date_review,
                    possible_export=possible_export,
                    duration_sec=duration,
                    camera_make=make,
                    camera_model=model,
                    location_iso6709=loc,
                )
            )

    assign_day_labels(items, start_date=start_date, rollover_hour=int(config.get("day_rollover_hour", 5)))
    return items


def detect_filesystem_type(path: Path) -> str:
    """Return lowercase macOS filesystem type (e.g., apfs, exfat, msdos)."""
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        df_proc = subprocess.run(
            ["/bin/df", str(target)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [ln.strip() for ln in (df_proc.stdout or "").splitlines() if ln.strip()]
        if len(lines) < 2:
            return "unknown"
        dev = lines[1].split()[0]
        mount_proc = subprocess.run(
            ["/sbin/mount"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for ln in (mount_proc.stdout or "").splitlines():
            if ln.startswith(dev + " "):
                m = re.search(r"\(([^,\)]+)", ln)
                if m:
                    return m.group(1).strip().lower()
    except Exception:
        return "unknown"
    return "unknown"


def is_symlink_friendly_fs(fs_type: str) -> bool:
    return fs_type in {"apfs", "hfs", "hfs+"}
