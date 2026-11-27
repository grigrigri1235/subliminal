"""Download MNIST into ROOT/data once, so the talk needs no network.

    python scripts/download_mnist.py

Idempotent: a second run finds the files and downloads nothing.
This is the ONLY place in the repo that downloads data.
"""
from pathlib import Path

from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    for train in (True, False):
        ds = datasets.MNIST(str(DATA), train=train, download=True)
        print(f"MNIST {'train' if train else 'test '}: {len(ds):>6} images")
    raw = DATA / "MNIST" / "raw"
    total = sum(f.stat().st_size for f in raw.iterdir() if f.is_file())
    print(f"path: {raw}\nsize: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
