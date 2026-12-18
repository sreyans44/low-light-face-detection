"""Small project-level I/O helpers."""
import json
import os
import tempfile
from pathlib import Path


def atomic_write_json(path, payload):
    """Write JSON without truncating an existing result if serialization fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_split_ids(split, tuning_ids_file, evaluation_ids_file, limit=None):
    """Load an ordered split and reject malformed or duplicate image IDs."""
    if split not in {"tuning", "evaluation"}:
        raise ValueError(f"Unknown split: {split}")
    ids_path = Path(tuning_ids_file if split == "tuning" else evaluation_ids_file)
    with ids_path.open(encoding="utf-8") as handle:
        image_ids = json.load(handle)
    if not isinstance(image_ids, list):
        raise ValueError(f"Image IDs must be a JSON list: {ids_path}")
    normalized = []
    for image_id in image_ids:
        if isinstance(image_id, bool) or not isinstance(image_id, (str, int)):
            raise ValueError(f"Invalid image ID in {ids_path}: {image_id!r}")
        value = str(image_id)
        if not value or value.strip() != value:
            raise ValueError(f"Invalid image ID in {ids_path}: {image_id!r}")
        normalized.append(value)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Duplicate image IDs in {ids_path}")
    if limit is not None:
        normalized = normalized[:limit]
    if not normalized:
        raise ValueError(f"No {split} images selected.")
    return normalized


def validate_prediction_ids(saved_predictions, expected_ids, split):
    if not isinstance(saved_predictions, dict):
        raise ValueError("Prediction JSON must be an object keyed by image ID.")
    expected = {str(image_id) for image_id in expected_ids}
    actual = set(saved_predictions)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(
            f"Prediction image IDs do not match selected {split} subset: "
            f"{len(missing)} missing, {len(extra)} unexpected."
        )
