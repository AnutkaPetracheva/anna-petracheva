from __future__ import annotations

from .solution import train as fit_and_save


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--seed", type=int, default=322)
    a = p.parse_args()
    fit_and_save(a.train, a.model_dir, a.seed)


if __name__ == "__main__":
    main()
