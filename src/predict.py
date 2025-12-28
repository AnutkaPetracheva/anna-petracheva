from __future__ import annotations

from .solution import predict as predict_and_save


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    predict_and_save(a.train, a.test, a.model_dir, a.out)


if __name__ == "__main__":
    main()
