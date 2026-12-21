#!/usr/bin/env python3
"""Upload a staged release directory to HuggingFace Hub or ModelScope using environment credentials only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("hf", "modelscope"), required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not args.staging_dir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {args.staging_dir}")

    if args.platform == "hf":
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "Set HF_TOKEN in environment before uploading to HuggingFace Hub."
            )
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True
        )
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(args.staging_dir),
        )
    else:
        token = os.environ.get("MODELSCOPE_API_TOKEN")
        if not token:
            raise RuntimeError(
                "Set MODELSCOPE_API_TOKEN in environment before uploading to ModelScope."
            )
        from modelscope.hub.api import HubApi

        api = HubApi()
        api.login(token)
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(args.staging_dir),
        )


if __name__ == "__main__":
    main()
