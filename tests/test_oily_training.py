from pathlib import Path

import pytest
from dataset import add_extra_samples, list_samples, split_samples
from mobilenetv2 import CLASS_NAMES
from PIL import Image
from train import compute_metrics

PER_CLASS = 20


def fake_samples() -> tuple[list[Path], list[int]]:
    paths = [
        Path(f"{name}/{i:03d}.png") for name in CLASS_NAMES for i in range(PER_CLASS)
    ]
    labels = [label for label in range(len(CLASS_NAMES)) for _ in range(PER_CLASS)]
    return paths, labels


def write_images(root: Path, counts: dict[str, int]) -> None:
    for class_name, count in counts.items():
        (root / class_name).mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (8, 8)).save(root / class_name / f"{i}.png")


def test_split_is_deterministic():
    assert split_samples(*fake_samples(), seed=42) == split_samples(
        *fake_samples(), seed=42
    )


def test_split_is_disjoint_and_complete():
    paths, _ = fake_samples()
    splits = split_samples(*fake_samples(), seed=42)
    sets = [set(split_paths) for split_paths, _ in splits.values()]
    assert sum(len(s) for s in sets) == len(paths)
    assert set.union(*sets) == set(paths)


def test_split_is_stratified_70_15_15():
    splits = split_samples(*fake_samples(), seed=42)
    expected = {"train": 14, "val": 3, "test": 3}
    for name, (_, labels) in splits.items():
        for label in range(len(CLASS_NAMES)):
            assert labels.count(label) == expected[name]


def test_list_samples_skips_missing_classes_and_other_files(tmp_path):
    write_images(tmp_path, {"oily": 2})
    (tmp_path / "oily" / "notes.txt").write_text("pas une image")
    paths, labels = list_samples(tmp_path)
    assert [p.name for p in paths] == ["0.png", "1.png"]
    assert labels == [CLASS_NAMES.index("oily")] * 2


def test_extra_samples_go_to_train_only(tmp_path):
    write_images(tmp_path, {"dry": 1, "oily": 2})
    splits = split_samples(*fake_samples(), seed=42)
    merged = add_extra_samples(splits, tmp_path)
    assert merged["val"] == splits["val"]
    assert merged["test"] == splits["test"]
    train_paths, train_labels = merged["train"]
    assert len(train_paths) == len(splits["train"][0]) + 3
    assert (
        train_labels[-3:]
        == [CLASS_NAMES.index("dry")] + [CLASS_NAMES.index("oily")] * 2
    )


def test_compute_metrics_on_hand_computed_case():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics[f"precision_{CLASS_NAMES[1]}"] == pytest.approx(2 / 3)
    assert metrics[f"recall_{CLASS_NAMES[1]}"] == pytest.approx(1.0)
    assert metrics[f"f1_{CLASS_NAMES[2]}"] == pytest.approx(2 / 3)
    assert metrics["f1_macro"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
