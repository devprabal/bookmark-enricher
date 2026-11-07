import hashlib
import logging
import os
import sqlite3
import sys
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

from bookmark_common import all_bookmarks, auth_headers, page_text, require_setting

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("bookmark-embed")


def make_document(bookmark: dict, content: str, prefix: str) -> str:
    parts = [
        bookmark["title"],
        bookmark["description"],
        bookmark["url"],
        content,
    ]
    return prefix + "\n".join(part for part in parts if part)


def make_signature(
    bookmark: dict,
    content: str,
    model: str,
    dimension: int,
    prefix: str,
) -> str:
    raw = (
        f"{model}|{dimension}|{prefix}|{bookmark['url']}|{bookmark['title']}|"
        f"{bookmark['description']}|{content}"
    )
    return hashlib.sha1(raw.encode()).hexdigest()


def embed(
    client: httpx.Client,
    base_url: str,
    model: str,
    api_key: str,
    text: str,
    max_chars: int,
    dimension: int,
    url: str,
) -> np.ndarray:
    log.info("Sending embedding request to llama server for URL %s (model=%s)", url, model)
    response = client.post(
        f"{base_url}/embeddings",
        headers=auth_headers(api_key, "Bearer"),
        json={"model": model, "input": text[:max_chars]},
        timeout=180,
    )
    response.raise_for_status()
    log.info(
        "Received successful embedding response from llama server for URL %s (HTTP %d)",
        url,
        response.status_code,
    )
    vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Embedding model returned an empty or invalid vector")
    if dimension > vector.size:
        raise ValueError(f"EMBED_DIM={dimension} exceeds model vector size {vector.size}")
    if dimension and dimension < vector.size:
        vector = vector[:dimension]
    norm = np.linalg.norm(vector)
    return vector / (norm if norm else 1.0)


def initialize_db(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS bm (
            id INTEGER PRIMARY KEY,
            url TEXT,
            title TEXT,
            description TEXT,
            emb BLOB,
            enriched INTEGER DEFAULT 0,
            sig TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS bm_fts USING fts5(url, title, description);
        """
    )
    columns = {row[1] for row in db.execute("PRAGMA table_info(bm)")}
    if "content" not in columns:
        db.execute("ALTER TABLE bm ADD COLUMN content TEXT")
    db.commit()


def save_bookmark(
    db: sqlite3.Connection,
    bookmark: dict,
    content: str,
    signature: str,
    vector: np.ndarray,
) -> None:
    with db:
        db.execute(
            """
            INSERT OR REPLACE INTO bm
                (id, url, title, description, emb, enriched, sig, content)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                bookmark["id"],
                bookmark["url"],
                bookmark["title"],
                bookmark["description"],
                vector.tobytes(),
                signature,
                content,
            ),
        )
        db.execute("DELETE FROM bm_fts WHERE rowid=?", (bookmark["id"],))
        db.execute(
            "INSERT INTO bm_fts (rowid, url, title, description) VALUES (?, ?, ?, ?)",
            (bookmark["id"], bookmark["url"], bookmark["title"], bookmark["description"]),
        )


def run() -> int:
    linkding_url = require_setting("LINKDING_URL").rstrip("/")
    linkding_token = require_setting("LINKDING_TOKEN")
    embed_url = os.environ.get("EMBED_BASE_URL", "http://localhost:8080/v1").rstrip("/")
    embed_model = require_setting("EMBED_MODEL")
    embed_key = os.environ.get("EMBED_API_KEY", "").strip()
    document_prefix = os.environ.get("EMBED_DOC_PREFIX", "passage:").strip()
    document_prefix = f"{document_prefix} " if document_prefix else ""
    dimension = int(os.environ.get("EMBED_DIM", "0"))
    content_chars = int(os.environ.get("EMBED_CONTENT_CHARS", "3000"))
    max_chars = int(os.environ.get("EMBED_MAX_CHARS", "8000"))
    if dimension < 0 or content_chars < 0 or max_chars <= 0:
        raise ValueError("EMBED_DIM and EMBED_CONTENT_CHARS must be non-negative; EMBED_MAX_CHARS must be positive")

    db_path = Path(os.environ.get("DB_PATH", "index.db")).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=30) as client:
        bookmarks = list(all_bookmarks(client, linkding_url, linkding_token))
        db = sqlite3.connect(db_path)
        try:
            initialize_db(db)
            seen = set()
            embedded = unchanged = 0
            failed_bookmarks: list[str] = []
            total = len(bookmarks)
            for progress, item in enumerate(bookmarks, start=1):
                bookmark = {
                    "id": int(item["id"]),
                    "url": str(item["url"]),
                    "title": str(item.get("title") or item.get("website_title") or "").strip(),
                    "description": str(item.get("description") or "").strip(),
                }
                seen.add(bookmark["id"])
                log.info("Linkding fetch OK; fetched bookmark URL: %s", bookmark["url"])
                try:
                    existing = db.execute(
                        "SELECT sig, content, emb FROM bm WHERE id=?", (bookmark["id"],)
                    ).fetchone()
                    content = existing[1] if existing and existing[1] is not None else ""
                    if existing is None or existing[1] is None:
                        content = page_text(client, bookmark["url"])[:content_chars]

                    signature = make_signature(
                        bookmark, content, embed_model, dimension, document_prefix
                    )
                    if existing and existing[0] == signature and existing[2] is not None:
                        unchanged += 1
                        log.info("Skipping unchanged bookmark: %s", bookmark["url"])
                    else:
                        vector = embed(
                            client,
                            embed_url,
                            embed_model,
                            embed_key,
                            make_document(bookmark, content, document_prefix),
                            max_chars,
                            dimension,
                            bookmark["url"],
                        )
                        save_bookmark(db, bookmark, content, signature, vector)
                        embedded += 1
                        log.info("Embedded bookmark %s: %s", bookmark["id"], bookmark["url"])
                except (
                    httpx.HTTPError,
                    ValueError,
                    KeyError,
                    TypeError,
                    sqlite3.Error,
                ) as error:
                    failed_bookmarks.append(
                        f"{bookmark['url']} (id={bookmark['id']}): "
                        f"{type(error).__name__}: {error}"
                    )
                    log.exception(
                        "Could not embed bookmark %s (%s): %s",
                        bookmark["id"],
                        bookmark["url"],
                        error,
                    )

                log.info("Progress: %d/%d bookmarks done", progress, total)

            stale_ids = [
                row[0]
                for row in db.execute("SELECT id FROM bm").fetchall()
                if row[0] not in seen
            ]
            with db:
                for bookmark_id in stale_ids:
                    db.execute("DELETE FROM bm WHERE id=?", (bookmark_id,))
                    db.execute("DELETE FROM bm_fts WHERE rowid=?", (bookmark_id,))
        finally:
            db.close()

    log.info(
        "Embedding pass complete: %d embedded, %d unchanged, %d failed; database: %s",
        embedded,
        unchanged,
        len(failed_bookmarks),
        db_path,
    )
    if failed_bookmarks:
        log.info("Failed bookmarks:\n%s", "\n".join(failed_bookmarks))
    else:
        log.info("Failed bookmarks: none")
    return 1 if failed_bookmarks else 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (httpx.HTTPError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        log.error("%s", error)
        sys.exit(1)
