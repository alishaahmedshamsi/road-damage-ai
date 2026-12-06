from pathlib import Path

from PIL import Image

from src.validate import main, validate_dataset


def make_dataset(root: Path, labels: dict[str, str], corrupt: list[str] | None = None) -> Path:
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    for name, text in labels.items():
        Image.new("RGB", (64, 64), "gray").save(root / "images" / "train" / f"{name}.jpg")
        (root / "labels" / "train" / f"{name}.txt").write_text(text)
    for name in corrupt or []:
        (root / "images" / "train" / f"{name}.jpg").write_bytes(b"not an image")
    return root


def test_clean_dataset_passes(tmp_path):
    data = make_dataset(tmp_path, {"a": "0 0.5 0.5 0.2 0.2\n", "b": "3 0.4 0.4 0.1 0.3\n"})
    report = validate_dataset(data, num_classes=4)
    assert report["num_bad_files"] == 0
    assert report["class_counts"] == {"0": 1, "3": 1}
    assert main(["--data", str(data), "--num-classes", "4"]) == 0


def test_bad_class_id_is_caught(tmp_path):
    data = make_dataset(tmp_path, {"a": "9 0.5 0.5 0.2 0.2\n"})
    report = validate_dataset(data, num_classes=4)
    assert report["num_bad_files"] == 1


def test_out_of_range_coordinates_are_caught(tmp_path):
    data = make_dataset(tmp_path, {"a": "0 1.5 0.5 0.2 0.2\n"})
    assert validate_dataset(data, num_classes=4)["num_bad_files"] == 1


def test_corrupt_image_is_caught(tmp_path):
    data = make_dataset(tmp_path, {"a": "0 0.5 0.5 0.2 0.2\n"}, corrupt=["broken"])
    assert validate_dataset(data, num_classes=4)["num_bad_files"] == 1


def test_pipeline_fails_when_too_much_bad_data(tmp_path):
    data = make_dataset(tmp_path, {"a": "0 0.5 0.5 0.2\n", "b": "7 0.5 0.5 0.2 0.2\n"})
    assert main(["--data", str(data), "--num-classes", "4"]) == 1
