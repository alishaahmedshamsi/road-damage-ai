# Part B: data pipeline, run inside a Kaggle notebook.
#
# Source -> Ingestion -> Validation -> Versioned data
#
# Before running:
#   1. Add data: "MWPD+RDD_INDIA_JAPAN dataset" (badri467/mwpd-rdd-india-japan-dataset)
#   2. Settings: Internet ON (needs a verified phone number). No GPU needed for this step.
#
# Output (in /kaggle/working):
#   road-damage-data/{v1,v2,holdout}   the three sets, each with a YOLO data.yaml
#   road-damage-data/reports/          validation report per set
#   dvc_fingerprints/                  v1.dvc, v2.dvc, holdout.dvc: commit these to GitHub
#
# After it finishes: Output panel -> "New Dataset" -> name it "road-damage-data", Private.
# That becomes version 1 of our versioned data store.

# %% 1. Install tools and get our code
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "dvc"], check=True)
subprocess.run(["rm", "-rf", "/tmp/repo"], check=True)
subprocess.run(["git", "clone", "-q", "https://github.com/alishaahmedshamsi/road-damage-ai.git",
                "/tmp/repo"], check=True)
sys.path.insert(0, "/tmp/repo")

# %% 2. Ingestion: find the source dataset and look at how files are named
import re
from collections import Counter
from pathlib import Path

candidates = [p for p in Path("/kaggle/input").rglob("RDD_Combined") if p.is_dir()]
assert candidates, "Attach the MWPD+RDD_INDIA_JAPAN dataset to this notebook first"
SOURCE = candidates[0]
print("source:", SOURCE)

names = [p.name for p in (SOURCE / "images").rglob("*") if p.is_file()]
prefixes = Counter(re.split(r"[_\-\d]", n, maxsplit=1)[0] or "(starts with digit)" for n in names)
print(f"{len(names)} images. Most common file name prefixes:")
for prefix, n in prefixes.most_common(15):
    print(f"  {prefix!r}: {n}")

# %% 3. Decide which images are "new conditions" (v2)
# RDD2022 dashcam images are named India_xxxxx / Japan_xxxxx. Everything else came
# from MWPD (multi-weather potholes) and becomes v2, the drift data.
rdd = sum(n for p, n in prefixes.items() if p in ("India", "Japan"))
if rdd == 0:
    raise SystemExit("No India_/Japan_ prefixes found. Look at the prefixes above and set V2_REGEX by hand.")
V2_REGEX = r"^(?!India_|Japan_)"
print(f"RDD images (v1 pool): {rdd}, MWPD images (v2 pool): {len(names) - rdd}")

# %% 4. Split into holdout / v1 / v2
from src.split_data import split

OUT = Path("/kaggle/working/road-damage-data")
subprocess.run(["rm", "-rf", str(OUT)], check=True)
counts = split(SOURCE, OUT, seed=42, holdout=0.08, v2_regex=V2_REGEX, v1_max=4000)
print(counts)

# %% 5. Validation: stop here if any set has bad data
from src.validate import main as validate

reports = OUT / "reports"
results = {}
for name in ("v1", "v2", "holdout"):
    print(f"\n--- validating {name} ---")
    results[name] = validate(["--data", str(OUT / name), "--num-classes", "4",
                              "--report", str(reports / f"validation_{name}.json")])
assert all(code == 0 for code in results.values()), f"validation failed: {results}"
print("\nAll sets passed validation")

# %% 6. Versioning: DVC fingerprints (hashes) of each set
# --no-commit records the hash without copying the data into a DVC cache,
# so the files stay on Kaggle and only the small .dvc files go to GitHub.
FP = Path("/kaggle/working/dvc_fingerprints")
subprocess.run(["rm", "-rf", str(FP), str(OUT / ".dvc")], check=True)
subprocess.run(["dvc", "init", "--no-scm", "-q"], cwd=OUT, check=True)
FP.mkdir()
for name in ("v1", "v2", "holdout"):
    subprocess.run(["dvc", "add", "--no-commit", "-q", name], cwd=OUT, check=True)
    (FP / f"{name}.dvc").write_text((OUT / f"{name}.dvc").read_text())
    print((FP / f"{name}.dvc").read_text())
subprocess.run(["rm", "-rf", str(OUT / ".dvc"), str(OUT / ".dvcignore")], check=True)
for f in OUT.glob("*.dvc"):
    f.unlink()
for f in OUT.glob(".gitignore"):
    f.unlink()

# %% 7. Summary
import json

print(json.dumps(json.loads((OUT / "split_summary.json").read_text()), indent=2))
print("\nNext: Output panel -> New Dataset -> 'road-damage-data' (Private).")
print("Then commit the files in /kaggle/working/dvc_fingerprints to the repo under data/.")
