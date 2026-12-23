# Contributing to trip-media-sorter

1. Never commit personal photos, `known_faces/`, `models/*.onnx`, or `runs/` outputs.
2. Keep `--dry-run` as the default for all filesystem operations and ensure `undo_sort.py` can reverse every new output path type.
3. Run syntax and unit checks before opening a PR:
   ```bash
   python3 -m compileall -q scripts tests
   python3 -m unittest discover -s tests -v
   ```
