from pathlib import Path

from PIL import Image

from src.split_data import split


def make_source(root: Path, names: list[str]) -> Path:
    for sub in ("train", "val"):
        (root / "images" / sub).mkdir(parents=True)
        (root / "labels" / sub).mkdir(parents=True)
    for i, name in enumerate(names):
        sub = "train" if i % 2 == 0 else "val"
        Image.new("RGB", (32, 32)).save(root / "images" / sub / f"{name}.jpg")
        (root / "labels" / sub / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    return root


def count(folder: Path) -> int:
    return len(list(folder.rglob("*.jpg"))) if folder.exists() else 0


def test_regex_routes_weather_images_to_v2(tmp_path):
    names = [f"India_{i:03d}" for i in range(40)] + [f"rain_{i:03d}" for i in range(20)]
    src = make_source(tmp_path / "src", names)
    out = tmp_path / "out"
    counts = split(src, out, seed=1, holdout=0.1, v2_regex=r"^(?!India_|Japan_)")

    v2_names = [p.name for p in (out / "v2").rglob("*.jpg")]
    assert v2_names and all(n.startswith("rain_") for n in v2_names)
    v1_names = [p.name for p in (out / "v1").rglob("*.jpg")]
    assert all(n.startswith("India_") for n in v1_names)
    assert counts["holdout"] == 4 + 2  # 10% of each group


def test_no_image_is_in_two_sets(tmp_path):
    names = [f"Japan_{i:03d}" for i in range(30)] + [f"fog_{i:03d}" for i in range(10)]
    src = make_source(tmp_path / "src", names)
    out = tmp_path / "out"
    split(src, out, seed=3, holdout=0.1, v2_keyword="fog")
    seen = [p.name for p in out.rglob("*.jpg")]
    assert len(seen) == len(set(seen)) == 40


def test_v1_max_limits_training_size(tmp_path):
    src = make_source(tmp_path / "src", [f"India_{i:03d}" for i in range(50)])
    out = tmp_path / "out"
    counts = split(src, out, seed=0, holdout=0.1, v1_max=20)
    assert counts["v1_train"] + counts["v1_val"] == 20
    assert count(out / "v1") == 20


def test_same_seed_gives_same_holdout(tmp_path):
    src = make_source(tmp_path / "src", [f"India_{i:03d}" for i in range(50)])
    split(src, tmp_path / "a", seed=7, holdout=0.2)
    split(src, tmp_path / "b", seed=7, holdout=0.2)
    a = sorted(p.name for p in (tmp_path / "a" / "holdout").rglob("*.jpg"))
    b = sorted(p.name for p in (tmp_path / "b" / "holdout").rglob("*.jpg"))
    assert a == b


def test_duplicate_file_names_are_kept_once(tmp_path):
    src = make_source(tmp_path / "src", [f"Japan_{i:03d}" for i in range(20)])
    # same name in the other folder, like the real dataset
    Image.new("RGB", (32, 32)).save(src / "images" / "val" / "Japan_000.jpg")
    (src / "labels" / "val" / "Japan_000.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    out = tmp_path / "out"
    counts = split(src, out, seed=0, holdout=0.2)
    total = counts["holdout"] + counts["v1_train"] + counts["v1_val"] + counts["v2"]
    assert total == 20
    assert len(list(out.rglob("Japan_000.jpg"))) == 1


def test_data_yaml_written(tmp_path):
    src = make_source(tmp_path / "src", [f"India_{i:03d}" for i in range(20)])
    out = tmp_path / "out"
    split(src, out, seed=0)
    text = (out / "v1" / "data.yaml").read_text()
    assert "nc: 4" in text and "pothole" in text
