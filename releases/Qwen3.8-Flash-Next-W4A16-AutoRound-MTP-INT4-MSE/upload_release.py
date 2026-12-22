#!/usr/bin/env python3
"""Validate a staged release directory against SHA256SUMS and upload to HuggingFace Hub or ModelScope."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

LARGE_HASH_SKIP_BYTES = 128 * 1024 * 1024


def verify_staging_manifest(
    staging_dir: Path, *, verify_all_hashes: bool = False
) -> list[str]:
    sha_file = staging_dir / "SHA256SUMS"
    if not sha_file.is_file():
        raise FileNotFoundError(
            f"Missing SHA256SUMS in staging directory: {staging_dir}"
        )

    expected: dict[str, str] = {}
    for raw in sha_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, rel_path = line.split(None, 1)
        rel = rel_path.strip()
        target = staging_dir / rel
        if target.is_symlink():
            raise RuntimeError(
                f"Refusing to upload symlink in staging directory: {target}"
            )
        if not target.is_file() or target.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty release artifact listed in SHA256SUMS: {target}"
            )
        if verify_all_hashes or target.stat().st_size <= LARGE_HASH_SKIP_BYTES:
            h = hashlib.sha256()
            with target.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise RuntimeError(
                    f"SHA-256 mismatch for {rel}: expected {digest}, got {h.hexdigest()}"
                )
        expected[rel] = digest

    actual_files = {
        str(p.relative_to(staging_dir))
        for p in staging_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    allowed = set(expected.keys()) | {"SHA256SUMS"}
    unexpected = sorted(actual_files - allowed)
    if unexpected:
        raise RuntimeError(
            f"Unexpected unlisted files in staging directory: {unexpected}"
        )
    return sorted(allowed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=("hf", "modelscope"), required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--verify-all-hashes",
        action="store_true",
        help="Re-hash multi-GB safetensors shards in addition to metadata/docs before upload.",
    )
    args = parser.parse_args()

    if not args.staging_dir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {args.staging_dir}")
    verify_staging_manifest(args.staging_dir, verify_all_hashes=args.verify_all_hashes)

    if args.platform == "hf":
        from huggingface_hub import HfApi, get_token

        token = os.environ.get("HF_TOKEN") or get_token()
        if not token:
            raise RuntimeError(
                "Authenticate via `hf auth login` or set HF_TOKEN before uploading to HuggingFace Hub."
            )

        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True
        )
        info = api.repo_info(repo_id=args.repo_id, repo_type="model")
        if bool(info.private) != bool(args.private):
            raise RuntimeError(
                f"Destination repo {args.repo_id} visibility private={info.private} "
                f"does not match requested --private={args.private}"
            )
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(args.staging_dir),
        )
    else:
        from modelscope.hub.api import HubApi, ModelScopeConfig
        from modelscope.hub.constants import ModelVisibility
        from modelscope.hub.errors import InvalidParameter, RequestError
        from requests.exceptions import HTTPError

        cookies = ModelScopeConfig.get_cookies() or []
        saved_ms_token = next(
            (c.value for c in cookies if getattr(c, "name", None) == "m_session_id"),
            None,
        )
        token = os.environ.get("MODELSCOPE_API_TOKEN") or saved_ms_token
        if not token:
            raise RuntimeError(
                "Authenticate via `modelscope login` or set MODELSCOPE_API_TOKEN before uploading to ModelScope."
            )

        # Isolate HOME / MODELSCOPE_CACHE inside an ephemeral directory so SDK login
        # never persists credentials or cookies to the host filesystem.
        with tempfile.TemporaryDirectory(prefix="ms_ephemeral_auth_") as tmp_dir:
            old_home = os.environ.get("HOME")
            old_cache = os.environ.get("MODELSCOPE_CACHE")
            os.environ["HOME"] = tmp_dir
            os.environ["MODELSCOPE_CACHE"] = os.path.join(tmp_dir, "cache")
            try:
                api = HubApi()
                api.login(token)
                vis = (
                    ModelVisibility.PRIVATE if args.private else ModelVisibility.PUBLIC
                )
                try:
                    api.create_model(
                        model_id=args.repo_id, visibility=vis, license="other"
                    )
                except (HTTPError, RequestError, InvalidParameter, ValueError) as exc:
                    if args.private:
                        raise RuntimeError(
                            f"Could not create new private ModelScope repo {args.repo_id}; "
                            "verify repository does not already exist as public before uploading."
                        ) from exc
                    msg = str(exc).lower()
                    if "exist" not in msg and "已存在" not in str(exc):
                        raise
                api.upload_folder(
                    repo_id=args.repo_id,
                    folder_path=str(args.staging_dir),
                )
            finally:
                if old_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home
                if old_cache is None:
                    os.environ.pop("MODELSCOPE_CACHE", None)
                else:
                    os.environ["MODELSCOPE_CACHE"] = old_cache


if __name__ == "__main__":
    main()
