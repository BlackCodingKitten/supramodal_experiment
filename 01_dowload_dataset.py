
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent

# Project directories
for folder in [
    "data/raw",
    "data/processed",
    "models",
    "scripts",
    "activations",
    "results",
    "figures"
]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

# Dataset configuration
REPO_ID = "RyanWW/XModBench"

api = HfApi()

revision = api.dataset_info(REPO_ID).sha

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    revision=revision
)

# Select relevant annotation files
selected_files = [
    f for f in files
    if f.startswith("data/")
    and f.endswith(".jsonl")
    and Path(f).stem in ["audio_text", "video_text"]
]

print("Selected files:", selected_files)

if len(selected_files) != 2:
    raise RuntimeError(
        "Check the available annotation filenames."
    )

# Download annotations locally
for filename in selected_files:
    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        local_dir=ROOT / "data" / "raw"
    )

    print(f"Downloaded: {path}")

(ROOT / "data" / "raw" / "revision.txt").write_text(
    revision, encoding="utf-8"
)

print("\nDownload completed.")
print("Dataset revision:", revision)
