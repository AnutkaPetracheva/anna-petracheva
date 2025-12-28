from __future__ import annotations

import os
from pathlib import Path

from .solution import train, predict


def pick(a: str, b: str) -> str:
    if Path(a).exists():
        return a
    return b


def main() -> None:
    data_dir = os.environ.get("DATA_DIR", "/data")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    model_dir = os.environ.get("MODEL_DIR", "/models")
    seed = int(os.environ.get("SEED", "322"))
    force_train = os.environ.get("FORCE_TRAIN", "0") == "1"

    train_csv = pick(os.path.join(data_dir, "train.csv"), "train.csv")
    test_csv = pick(os.path.join(data_dir, "test.csv"), "test.csv")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    mp05 = Path(model_dir) / "model_p05.cbm"
    mp95 = Path(model_dir) / "model_p95.cbm"

    if force_train or (not mp05.exists()) or (not mp95.exists()):
        train(train_csv=train_csv, model_dir=model_dir, seed=seed)

    out_csv = os.path.join(out_dir, "submission.csv")
    predict(train_csv=train_csv, test_csv=test_csv, model_dir=model_dir, out_csv=out_csv)


if __name__ == "__main__":
    main()
