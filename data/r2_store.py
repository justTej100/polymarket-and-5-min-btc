"""Where window files live.

R2Store talks to Cloudflare R2 through its S3-compatible API (boto3).
LocalStore is a plain folder with the same key layout, used for local
development, tests, and as the download cache for training.

Environment for R2:
    R2_ACCOUNT_ID         Cloudflare account id (endpoint host)
    R2_ACCESS_KEY_ID      R2 API token access key
    R2_SECRET_ACCESS_KEY  R2 API token secret
    R2_BUCKET             bucket name
    R2_PREFIX             key prefix, default "windows/"
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Protocol

DEFAULT_PREFIX = "windows/"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"


class WindowStore(Protocol):
    def put(self, key: str, blob: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def list_keys(self, prefix: str = DEFAULT_PREFIX) -> list[str]: ...


class LocalStore:
    """A folder laid out exactly like the bucket."""

    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        path.relative_to(self.root.resolve())  # refuse keys that escape the root
        return path

    def put(self, key: str, blob: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(path)  # atomic: readers never see half a file

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def has(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self, prefix: str = DEFAULT_PREFIX) -> list[str]:
        base = self.root
        if not base.exists():
            return []
        keys = [
            p.relative_to(base).as_posix()
            for p in base.rglob("*.json.gz")
            if p.is_file()
        ]
        return sorted(k for k in keys if k.startswith(prefix))


class R2Store:
    def __init__(
        self,
        account_id: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
    ) -> None:
        import boto3

        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
        )

    def put(self, key: str, blob: bytes) -> None:
        self._client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=blob,
            ContentType="application/json",
            ContentEncoding="gzip",
        )

    def get(self, key: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def list_keys(self, prefix: str = DEFAULT_PREFIX) -> list[str]:
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)


def r2_prefix() -> str:
    return os.environ.get("R2_PREFIX") or DEFAULT_PREFIX


def r2_from_env() -> Optional[R2Store]:
    """An R2Store if all four R2 variables are set, else None."""
    values = [
        (os.environ.get(name) or "").strip()
        for name in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
    ]
    if not all(values):
        return None
    return R2Store(*values)


def sync(source: WindowStore, cache: LocalStore, prefix: str = DEFAULT_PREFIX) -> list[str]:
    """Downloads every window in `source` missing from the local cache.

    Returns the keys that were downloaded.
    """
    fetched: list[str] = []
    for key in source.list_keys(prefix):
        if cache.has(key):
            continue
        cache.put(key, source.get(key))
        fetched.append(key)
    return fetched


if __name__ == "__main__":
    # uv run python -m data.r2_store  -> pull new windows from R2 into data/cache
    import logging

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    remote = r2_from_env()
    if remote is None:
        raise SystemExit("Set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET.")
    new = sync(remote, LocalStore(), r2_prefix())
    logging.info("downloaded %d new window(s) into %s", len(new), DEFAULT_CACHE_DIR)
