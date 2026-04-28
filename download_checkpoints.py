#!/usr/bin/env python3
"""
Download pretrained checkpoints for EDM and SemlaFlow from the Hugging Face
Hub into the directory structure expected by the generation scripts.

Usage:
    python download_checkpoints.py
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

HF_REPO = "xiaoyunw/force-field-guidance-checkpoints"

# (path-in-hf-repo, destination-relative-to-this-file)
FILES = [
    (
        "edm/conditional_model_updates_487_epochs.ckpt",
        "edm/checkpoints/conditional_model_updates_487_epochs.ckpt",
    ),
    ("edm/model_updates_738999.ckpt", "edm/checkpoints/model_updates_738999.ckpt"),
    (
        "semlaflow/chpt_1743387578_299_1265.pt",
        "semlaflow/checkpoints/chpt_1743387578_299_1265.pt",
    ),
    (
        "semlaflow/model_1743387578_299_1265.pt",
        "semlaflow/checkpoints/model_1743387578_299_1265.pt",
    ),
]


def main():
    root = Path(__file__).resolve().parent
    print(f"Downloading checkpoints from https://huggingface.co/{HF_REPO}")
    print(f"Destination: {root}")

    for hf_path, local_rel in FILES:
        dest = root / local_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  {hf_path}  ->  {local_rel}")
        cached = hf_hub_download(repo_id=HF_REPO, filename=hf_path)
        # hf_hub_download returns a cache path; symlink or copy to the
        # destination so the generation scripts find it on the expected path.
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            dest.symlink_to(cached)
        except OSError:
            import shutil

            shutil.copy2(cached, dest)

    print("Done. Checkpoints are ready.")


if __name__ == "__main__":
    main()
