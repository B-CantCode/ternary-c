"""Unzip the four MNIST .gz files in data/mnist/ (run from the repo folder:  python unpack_mnist.py).

Uses only the standard library, so it touches nothing in your torch environment.
"""
import gzip
import shutil
from pathlib import Path

folder = Path(__file__).resolve().parent / "data" / "mnist"
gz_files = sorted(folder.glob("*.gz"))
if not gz_files:
    raise SystemExit(f"no .gz files found in {folder}")

for gz in gz_files:
    out = gz.with_suffix("")          # train-images-idx3-ubyte.gz -> train-images-idx3-ubyte
    if out.exists():
        print("already there:", out.name)
        continue
    with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    print("unpacked:", out.name, out.stat().st_size, "bytes")
