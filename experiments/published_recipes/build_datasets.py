"""Rebuild the six datasets of arXiv:2503.02934 exactly as their download scripts do (XanaduAI/scaling-gqml,
paper/datasets/*), from the raw files in experiments/published_recipes/data_raw/. Writes data/<name>_{train,test}.npy
as uint8 0/1 arrays. Runs in .iqpopt-env (sklearn and pandas for the genomic split, h5py for scale-free).

Usage, from the repository root:
    experiments/published_recipes/.iqpopt-env/bin/python experiments/published_recipes/build_datasets.py
"""

import gzip
from pathlib import Path

import numpy as np

RAW = Path("experiments/published_recipes/data_raw")
OUT = Path("experiments/published_recipes/data")


def save(name, train, test):
    OUT.mkdir(parents=True, exist_ok=True)
    for split, x in (("train", train), ("test", test)):
        x = np.asarray(x)
        assert set(np.unique(x)) <= {0, 1}, (name, split, np.unique(x))
        np.save(OUT / f"{name}_{split}.npy", x.astype(np.uint8))
    print(f"{name}: train {np.shape(train)}, test {np.shape(test)}")


def main():
    csv = lambda p: np.loadtxt(p, delimiter=",", dtype=np.int64)
    save("2D_ising", csv(RAW / "ising/ising_4_4_T_3_train.csv"), csv(RAW / "ising/ising_4_4_T_3_test.csv"))
    save("8_blobs", csv(RAW / "blobs/16_spins_8_blobs_train.csv"), csv(RAW / "blobs/16_spins_8_blobs_test.csv"))
    # D-Wave (paper/datasets/dwave/download_data.py): reshape, first 10000 train, spins to bits (1 + x) / 2.
    d = RAW / "dwave/datasets/484-z8-100mus"
    tr = np.load(d / "train-484spins-3nn-uniform-100mus.npy", allow_pickle=False)
    te = np.load(d / "test-484spins-3nn-uniform-100mus.npy", allow_pickle=False)
    tr = ((1 + tr.reshape(tr.shape[0], -1)[:10000]) // 2)
    te = ((1 + te.reshape(te.shape[0], -1)) // 2)
    save("dwave", tr, te)
    # MNIST (paper/datasets/MNIST/download_data.py): torchvision train set in file order, first 50000 / last 10000,
    # pixel / 256 > 0.5. Parsed from the idx file torchvision itself downloads.
    with gzip.open(RAW / "mnist/train-images-idx3-ubyte.gz", "rb") as f:
        raw = f.read()
    assert int.from_bytes(raw[:4], "big") == 2051
    count = int.from_bytes(raw[4:8], "big")
    images = np.frombuffer(raw, np.uint8, offset=16).reshape(count, 784)
    bits = (images / 256 > 0.5).astype(np.int64)
    save("MNIST", bits[:50000], bits[-10000:])
    # Genomic (paper/datasets/genomic/download_data.py): drop the first two columns, np.random.seed(666), then
    # train_test_split(test_size=1/3) with the global NumPy state, as their script does.
    import pandas as pd
    from sklearn.model_selection import train_test_split
    np.random.seed(666)
    data = pd.read_csv(RAW / "genomic/805_SNP_1000G_real.hapt", sep=r"\s+", header=None).drop(columns=[0, 1]).values
    tr, te = train_test_split(data, test_size=1 / 3)
    save("genomic-805", tr, te)
    # Scale-free (PennyLane dataset "other/scale-free"): train and test as stored.
    import h5py
    with h5py.File(RAW / "scale_free/scale-free/scale-free.h5", "r") as f:
        print("scale-free h5 keys:", list(f.keys()))
        save("scale_free", np.asarray(f["train"]), np.asarray(f["test"]))


if __name__ == "__main__":
    main()
