from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.face_engine import compute_nms, dbscan_cosine, match_embedding
from scripts.media_meta import (
    MediaItem,
    assign_day_labels,
    get_time_bucket,
    is_hidden_or_sidecar,
    is_symlink_friendly_fs,
    parse_exif_datetime,
    parse_iso_datetime,
)
from scripts.sort_trip import apply_sorting, load_config, unique_dest_path
from scripts.undo_sort import undo_manifest


class TestTripMediaSorter(unittest.TestCase):
    def setUp(self) -> None:
        self.tz = ZoneInfo("Asia/Kolkata")
        self.buckets = {
            "Morning": [5, 12],
            "Afternoon": [12, 17],
            "Evening": [17, 20],
            "Night": [20, 5],
        }

    def test_time_buckets_wrap_midnight(self) -> None:
        self.assertEqual(get_time_bucket(5, self.buckets), "Morning")
        self.assertEqual(get_time_bucket(11, self.buckets), "Morning")
        self.assertEqual(get_time_bucket(12, self.buckets), "Afternoon")
        self.assertEqual(get_time_bucket(16, self.buckets), "Afternoon")
        self.assertEqual(get_time_bucket(17, self.buckets), "Evening")
        self.assertEqual(get_time_bucket(19, self.buckets), "Evening")
        self.assertEqual(get_time_bucket(20, self.buckets), "Night")
        self.assertEqual(get_time_bucket(23, self.buckets), "Night")
        self.assertEqual(get_time_bucket(0, self.buckets), "Night")
        self.assertEqual(get_time_bucket(4, self.buckets), "Night")

    def test_utc_to_ist_conversion(self) -> None:
        # 2026-12-18T07:21:29Z == 12:51:29+05:30 -> Afternoon, NOT Morning
        dt = parse_iso_datetime("2026-12-18T07:21:29.000000Z", self.tz)
        self.assertIsNotNone(dt)
        self.assertEqual(dt.hour, 12)
        self.assertEqual(dt.minute, 51)
        self.assertEqual(get_time_bucket(dt.hour, self.buckets), "Afternoon")

        dt_qt = parse_iso_datetime("2026-12-18T12:51:29+0530", self.tz)
        self.assertIsNotNone(dt_qt)
        self.assertEqual(dt_qt.hour, 12)
        self.assertEqual(dt_qt.strftime("%Y-%m-%d"), "2026-12-18")

    def test_exif_offset_parsing(self) -> None:
        dt = parse_exif_datetime("2026:12:18 09:52:32", "+05:30", self.tz)
        self.assertIsNotNone(dt)
        self.assertEqual(dt.hour, 9)
        self.assertEqual(dt.minute, 52)

    def test_sidecar_skip_and_fs_guard(self) -> None:
        self.assertTrue(is_hidden_or_sidecar("._IMG_1813.JPG"))
        self.assertTrue(is_hidden_or_sidecar(".DS_Store"))
        self.assertFalse(is_hidden_or_sidecar("IMG_1813.JPG"))
        self.assertTrue(is_symlink_friendly_fs("apfs"))
        self.assertFalse(is_symlink_friendly_fs("exfat"))

    def test_day_labels_assignment(self) -> None:
        def mk(date: str, review: bool = False) -> MediaItem:
            return MediaItem(
                path="/x", rel_path="x", filename="x.jpg", source_folder=".",
                media_type="photo", ext=".jpg", size_bytes=10,
                local_iso=f"{date}T10:00:00+05:30", local_date=date,
                hour=10, time_bucket="Morning", day_label="",
                date_source="file_mtime" if review else "exif_original",
                needs_date_review=review, possible_export=False,
            )
        items = [mk("2026-12-18"), mk("2026-12-19"), mk("2026-12-20"), mk("2026-12-10", review=True)]
        assign_day_labels(items, rollover_hour=5)
        self.assertEqual([i.day_label for i in items], ["Day_1", "Day_2", "Day_3", "Pre_Day_8"])

    def test_midnight_rollover_keeps_late_night_in_previous_day(self) -> None:
        m_18 = MediaItem(
            path="/a", rel_path="a", filename="a.jpg", source_folder=".",
            media_type="photo", ext=".jpg", size_bytes=10,
            local_iso="2026-12-18T10:00:00+05:30", local_date="2026-12-18",
            hour=10, time_bucket="Morning", day_label="",
            date_source="exif_original", needs_date_review=False, possible_export=False,
        )
        m_night = MediaItem(
            path="/b", rel_path="b", filename="b.jpg", source_folder=".",
            media_type="photo", ext=".jpg", size_bytes=10,
            local_iso="2026-12-19T00:10:00+05:30", local_date="2026-12-19",
            hour=0, time_bucket="Night", day_label="",
            date_source="exif_original", needs_date_review=False, possible_export=False,
        )
        m_next = MediaItem(
            path="/c", rel_path="c", filename="c.jpg", source_folder=".",
            media_type="photo", ext=".jpg", size_bytes=10,
            local_iso="2026-12-19T13:18:00+05:30", local_date="2026-12-19",
            hour=13, time_bucket="Afternoon", day_label="",
            date_source="exif_original", needs_date_review=False, possible_export=False,
        )
        assign_day_labels([m_18, m_night, m_next], rollover_hour=5)
        self.assertEqual([m_18.day_label, m_night.day_label, m_next.day_label], ["Day_1", "Day_1", "Day_2"])

    def test_nms_and_embedding_match_and_dbscan(self) -> None:
        boxes = np.array([[0, 0, 100, 100], [5, 5, 100, 100], [200, 200, 300, 300]], dtype=np.float32)
        scores = np.array([0.9, 0.7, 0.8], dtype=np.float32)
        keep = compute_nms(boxes, scores, iou_threshold=0.4)
        self.assertEqual(keep, [0, 2])

        a = np.zeros(512, dtype=np.float32); a[0] = 1.0
        b = np.zeros(512, dtype=np.float32); b[1] = 1.0
        name, sim = match_embedding(a, ["Alice", "Bob"], np.stack([a, b]), 0.42)
        self.assertEqual(name, "Alice")
        self.assertAlmostEqual(sim, 1.0, places=5)

        embs = np.stack([a, a, a, b, b, b], axis=0)
        labels = dbscan_cosine(embs, eps=0.2, min_samples=3)
        self.assertEqual(len(set(labels.tolist())), 2)
        self.assertNotIn(-1, labels.tolist())

    def test_apply_symlink_and_undo_roundtrip(self) -> None:
        cfg = load_config(REPO_ROOT / "config" / "default.yaml")
        cfg["sorting"]["flat_person_folders"] = False
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            f1 = src / "IMG_001.JPG"
            f1.write_bytes(b"fakejpeg")
            item = MediaItem(
                path=str(f1), rel_path="IMG_001.JPG", filename="IMG_001.JPG",
                source_folder="(root)", media_type="photo", ext=".jpg", size_bytes=8,
                local_iso="2026-12-18T09:00:00+05:30", local_date="2026-12-18",
                hour=9, time_bucket="Morning", day_label="Day_1",
                date_source="exif_original", needs_date_review=False, possible_export=False,
            )
            face_results = {"IMG_001.JPG": {"persons": ["Alice", "Bob"], "unknown_faces": 0}}
            manifest_path = root / "manifest.json"
            manifest = apply_sorting(
                [item], face_results, src, out, mode="symlink",
                apply_tags=False, cfg=cfg, manifest_path=manifest_path,
            )
            self.assertEqual(len(manifest["created_paths"]), 3)  # Day + Alice + Bob
            for p_str in manifest["created_paths"]:
                self.assertTrue(Path(p_str).is_symlink())
            removed, _ = undo_manifest(manifest_path)
            self.assertEqual(removed, 3)
            self.assertTrue(f1.exists())  # Original untouched!

    def test_trio_goes_exclusively_to_group_folder(self) -> None:
        cfg = load_config(REPO_ROOT / "config" / "default.yaml")
        cfg["sorting"]["flat_person_folders"] = False
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            f1 = src / "TRIO.JPG"
            f1.write_bytes(b"fakejpeg")
            item = MediaItem(
                path=str(f1), rel_path="TRIO.JPG", filename="TRIO.JPG",
                source_folder="(root)", media_type="photo", ext=".jpg", size_bytes=8,
                local_iso="2026-12-19T16:30:00+05:30", local_date="2026-12-19",
                hour=16, time_bucket="Afternoon", day_label="Day_2",
                date_source="exif_original", needs_date_review=False, possible_export=False,
            )
            fr = {"TRIO.JPG": {"persons": ["Alice", "Carol", "Bob"], "unknown_faces": 0}}
            manifest = apply_sorting(
                [item], fr, src, out, mode="symlink",
                apply_tags=False, cfg=cfg, manifest_path=root / "manifest.json",
            )
            self.assertEqual(len(manifest["created_paths"]), 2)  # Day + Group ONLY
            self.assertTrue(any("/02_By_Person/Group/Photos/TRIO.JPG" in p for p in manifest["created_paths"]))
            self.assertFalse(any("/02_By_Person/Bob/" in p for p in manifest["created_paths"]))

    def test_flat_person_folders_layout(self) -> None:
        cfg = load_config(REPO_ROOT / "config" / "default.yaml")
        self.assertTrue(cfg["sorting"]["flat_person_folders"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            for fn in ("SOLO.JPG", "TRIO.JPG", "SCENIC.JPG"):
                (src / fn).write_bytes(b"x")
            def mk(fn: str) -> MediaItem:
                return MediaItem(
                    path=str(src / fn), rel_path=fn, filename=fn,
                    source_folder="(root)", media_type="photo", ext=".jpg", size_bytes=1,
                    local_iso="2026-12-18T10:00:00+05:30", local_date="2026-12-18",
                    hour=10, time_bucket="Morning", day_label="Day_1",
                    date_source="exif_original", needs_date_review=False, possible_export=False,
                )
            items = [mk("SOLO.JPG"), mk("TRIO.JPG"), mk("SCENIC.JPG")]
            fr = {
                "SOLO.JPG": {"persons": ["Bob"], "unknown_faces": 0},
                "TRIO.JPG": {"persons": ["Alice", "Carol", "Bob"], "unknown_faces": 0},
                "SCENIC.JPG": {"persons": [], "unknown_faces": 0},
            }
            manifest = apply_sorting(
                items, fr, src, out, mode="symlink",
                apply_tags=False, cfg=cfg, manifest_path=root / "manifest.json",
            )
            paths = manifest["created_paths"]
            self.assertEqual(len(paths), 3)
            self.assertTrue((out / "Bob" / "Photos" / "SOLO.JPG").is_symlink())
            self.assertTrue((out / "Group" / "Photos" / "TRIO.JPG").is_symlink())
            self.assertTrue((out / "Other" / "Photos" / "SCENIC.JPG").is_symlink())
            self.assertFalse((out / "Bob" / "Photos" / "TRIO.JPG").exists())
            self.assertFalse((out / "01_By_Day").exists())

    def test_unique_dest_path_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "IMG_1.JPG").write_bytes(b"a")
            alt = unique_dest_path(d, "IMG_1.JPG", "Day 2/IMG_1.JPG")
            self.assertEqual(alt.name, "IMG_1_Day_2.JPG")


if __name__ == "__main__":
    unittest.main()
