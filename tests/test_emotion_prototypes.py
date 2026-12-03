import numpy as np
import pytest

from processing.emotion_prototypes import load_train_prototypes


def test_loads_only_train_prototypes(tmp_path):
    for split, offset in (("Train", 0), ("Test1", 10), ("Test2", 20)):
        bank = tmp_path / split
        bank.mkdir()
        for level in range(1, 8):
            np.save(bank / f"{level}.npy", np.array([offset + level]))

    prototypes = load_train_prototypes(tmp_path)

    assert set(prototypes) == set(range(1, 8))
    for level, embedding in prototypes.items():
        np.testing.assert_array_equal(embedding, np.array([level]))


def test_missing_train_prototype_raises_even_if_test_prototype_exists(tmp_path):
    test_bank = tmp_path / "Test1"
    test_bank.mkdir()
    np.save(test_bank / "1.npy", np.array([1]))

    with pytest.raises(FileNotFoundError) as error:
        load_train_prototypes(tmp_path)

    assert error.value.filename == str(tmp_path / "Train" / "1.npy")
