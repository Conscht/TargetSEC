"""Load the seven target arousal prototypes derived from MSP-Podcast Train."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


def load_train_prototypes(embedding_dir: str | Path) -> dict[int, np.ndarray]:
    """Use the same Train prototype bank for Development and Test1 audio."""
    bank = Path(embedding_dir).expanduser() / "Train"
    prototypes = {}
    for level in range(1, 8):
        path = bank / f"{level}.npy"
        contents = path.read_bytes()
        prototypes[level] = np.load(BytesIO(contents), allow_pickle=False)
        print(f"Train prototype {level}: {path.resolve()} (SHA-256 {hashlib.sha256(contents).hexdigest()})", flush=True)
    return prototypes
