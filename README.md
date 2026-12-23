# trip-media-sorter

100% offline, non-destructive photo and video organizer for macOS Finder. Sort shoots and trips by **Day**, **Time-of-Day**, **Media Type**, and **People** using local ONNX face embeddings (`yoloface_8n.onnx` + `arcface_w600k_r50.onnx`) — zero cloud uploads, zero extra bytes when using APFS symlinks.

## Key Features

- **Zero-destruction safety:** Never deletes or modifies original media files. Always defaults to `--dry-run`, writes CSV + JSON reports, and supports full rollback via `scripts/undo_sort.py`.
- **Timezone-accurate Day & Time-of-Day buckets:** Prevents UTC QuickTime video timestamps from shifting into the wrong morning/night bucket.
- **Multi-frame video face detection:** Samples upright frames via `ffmpeg` (handles portrait mobile rotation metadata).
- **exFAT-aware symlink hub:** Refuses unsafe symlinks on exFAT SSDs and defaults to an APFS symlink hub under `~/Pictures/SortedTrips` plus native macOS Finder tags.
- **Local Face Vault (`known_faces/`):** Gitignored by default—enroll once locally, reuse across trips.

## Quick Start

```bash
# 1. Supply your own local Python env (opencv-python, numpy, onnxruntime, pyyaml) + ffmpeg/ffprobe
# 2. Place yoloface_8n.onnx and arcface_w600k_r50.onnx into ./models/ (never commit weights)

# 3. Enroll reference faces locally
python3 scripts/enroll_faces.py --group-photo "/path/to/group.jpg" --names "Alice,Bob,Carol"

# 4. Dry-run preview first
python3 scripts/sort_trip.py --src "/path/to/raw_trip" --dry-run

# 5. Apply non-destructive symlinks + Finder Tags
python3 scripts/sort_trip.py --src "/path/to/raw_trip" --out "$HOME/Pictures/SortedTrips/MyTrip_Sorted" --apply

# 6. Roll back any run cleanly
python3 scripts/undo_sort.py runs/<run_folder>/manifest.json
```

## Configuration

Edit `config/default.yaml` to set your local `timezone` (e.g., `Asia/Kolkata`), `day_rollover_hour`, cosine thresholds, and flat vs. nested folder mode.

## Contributing & Security

- Never commit photos, `known_faces/`, model weights (`*.onnx`), or `runs/` manifests.
- See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT License — see [LICENSE](LICENSE).
