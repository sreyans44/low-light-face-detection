from pathlib import Path
import argparse
import json
import random
from project_config import IMAGE_DIR, DATA_DIR

SEED = 42
TUNING_SIZE = 100


def write_splits(tuning_ids, evaluation_ids, output_dir=DATA_DIR, force=False):
    output_dir = Path(output_dir)
    tuning_path = output_dir / "tuning_ids.json"
    evaluation_path = output_dir / "evaluation_ids.json"
    existing = [p.name for p in (tuning_path, evaluation_path) if p.exists()]
    if existing and not force:
        raise FileExistsError(
            "Refusing to overwrite existing split file(s): "
            + ", ".join(existing)
            + ". Pass --force only when intentionally regenerating the split."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning_path.write_text(json.dumps(tuning_ids, indent=4))
    evaluation_path.write_text(json.dumps(evaluation_ids, indent=4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    image_ids = sorted(int(p.stem) for p in IMAGE_DIR.glob("*.png"))
    random.Random(SEED).shuffle(image_ids)
    tuning_ids = sorted(image_ids[:TUNING_SIZE])
    evaluation_ids = image_ids[TUNING_SIZE:]
    write_splits(tuning_ids, evaluation_ids, force=args.force)
    print("Total images:", len(image_ids))
    print("Tuning images:", len(tuning_ids))
    print("Evaluation images:", len(evaluation_ids))
    print("Seed:", SEED)
    print("First 10 evaluation IDs:", evaluation_ids[:10])


if __name__ == "__main__":
    main()
