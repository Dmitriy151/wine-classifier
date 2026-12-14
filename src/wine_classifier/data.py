"""Dataset schema and fixed split, shared by training and tests."""

from functools import lru_cache

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.25
LABELS = ["Класс 1", "Класс 2", "Класс 3"]
FEATURE_LABELS = [
    "Алкоголь",
    "Яблочная кислота",
    "Зола",
    "Щёлочность золы",
    "Магний",
    "Всего фенолов",
    "Флавоноиды",
    "Нефлавоноидные фенолы",
    "Проантоцианины",
    "Интенсивность цвета",
    "Оттенок",
    "OD280/OD315",
    "Пролин",
]


def split_data():
    data = load_wine()
    return train_test_split(
        data.data,
        data.target,
        test_size=TEST_SIZE,
        stratify=data.target,
        random_state=SEED,
    )


@lru_cache(maxsize=1)
def schema() -> dict:
    data = load_wine()
    return {
        "dataset": "Wine / scikit-learn",
        "samples": len(data.target),
        "labels": LABELS,
        "features": [
            {"name": name, "label": label}
            for name, label in zip(data.feature_names, FEATURE_LABELS, strict=True)
        ],
        "examples": [
            {"label": LABELS[k], "values": data.data[i].tolist()}
            for k, i in enumerate([0, 70, 140])
        ],
    }


def dataset_hash() -> str:
    import hashlib

    data = load_wine()
    return hashlib.sha256(
        np.ascontiguousarray(data.data).tobytes()
        + np.ascontiguousarray(data.target).tobytes()
    ).hexdigest()
