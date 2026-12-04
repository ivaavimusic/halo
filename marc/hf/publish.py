"""Publish the MARC datasets (and later the model card) to the `singularity-layer` HuggingFace org.

Dry run by default: prints what would be created and uploaded. Uploading needs ``--yes`` and an ``HF_TOKEN`` with
write access to the org. Per the competition rules, publishing is the participant's decision and must happen before
the cutoff (Dec 10, 11:59 PM CET); nothing pushed later counts.

    uv run --no-project --with huggingface_hub python -m marc.hf.publish            # dry run
    HF_TOKEN=hf_... uv run --no-project --with huggingface_hub python -m marc.hf.publish --yes
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ORG = "singularity-layer"
ROOT = Path(__file__).resolve().parents[2]  # repository root, so the script runs from any directory
CARDS = Path(__file__).parent / "cards"
DATASETS = {  # cards are rendered with the build numbers by `python3 -m marc.hf.export`
    f"{ORG}/MARC-train": (ROOT / "data/hf/MARC-train", ROOT / "data/hf/MARC-train/README.md"),
    f"{ORG}/MARC-eval-unseen": (ROOT / "data/hf/MARC-eval-unseen", ROOT / "data/hf/MARC-eval-unseen/README.md"),
}
MODEL = (f"{ORG}/Singularity-MARC-0.8B", CARDS / "Singularity-MARC-0.8B.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish MARC datasets to HuggingFace (dry run unless --yes).")
    parser.add_argument("--yes", action="store_true", help="actually create repos and upload")
    parser.add_argument("--private", action="store_true", help="create private repos (judges cannot read private repos)")
    parser.add_argument("--model-card", action="store_true", help="also create the model repo with its card only")
    args = parser.parse_args()

    plan = []
    for repo, (folder, card) in DATASETS.items():
        files = sorted(p for p in Path(folder).rglob("*.jsonl"))
        if not files:
            raise SystemExit(f"{folder} is empty: run `python3 -m marc.hf.export` first")
        size = sum(p.stat().st_size for p in files) / 1e6
        plan.append(("dataset", repo, folder, card, files, size))
    if args.model_card:
        plan.append(("model", MODEL[0], None, MODEL[1], [], 0.0))

    for kind, repo, folder, card, files, size in plan:
        print(f"[{kind}] {repo}  card={card.name}  files={len(files)}  {size:.1f} MB  private={args.private}")
        for f in files:
            print(f"    {f}")
    if not args.yes:
        print("dry run: nothing uploaded (pass --yes with HF_TOKEN set to publish)")
        return

    from huggingface_hub import HfApi  # noqa: PLC0415 — only needed when publishing

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")
    api = HfApi(token=token)
    for kind, repo, folder, card, _files, _size in plan:
        api.create_repo(repo, repo_type=kind, private=args.private, exist_ok=True)
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo, repo_type=kind)
        if folder:
            api.upload_folder(folder_path=folder, repo_id=repo, repo_type=kind, allow_patterns=["*.jsonl"])
        print(f"published {kind} {repo}")


if __name__ == "__main__":
    main()
