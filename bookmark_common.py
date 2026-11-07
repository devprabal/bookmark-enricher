import logging
import os
from collections.abc import Iterator

import httpx
import trafilatura

PAGE_CHARS = 6000
log = logging.getLogger(__name__)


def require_setting(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing required setting {name} (copy .env.example to .env)")
    return value


def auth_headers(token: str, scheme: str) -> dict[str, str]:
    return {"Authorization": f"{scheme} {token}"} if token else {}


def all_bookmarks(
    client: httpx.Client, base_url: str, token: str
) -> Iterator[dict]:
    offset = 0
    while True:
        response = client.get(
            f"{base_url}/api/bookmarks/",
            params={"limit": 100, "offset": offset},
            headers=auth_headers(token, "Token"),
        )
        response.raise_for_status()
        results = response.json().get("results")
        if not isinstance(results, list):
            raise ValueError("Linkding response did not contain a bookmark results list")
        if not results:
            return
        yield from results
        offset += len(results)


def page_text(client: httpx.Client, url: str) -> str:
    try:
        response = client.get(
            url,
            follow_redirects=True,
            timeout=30,
            headers={"User-Agent": "Mozilla/5.0 (bookmark-enricher)"},
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        log.warning("Page fetch failed for %s: %s", url, error)
        return ""

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        return ""
    return (trafilatura.extract(response.text) or "")[:PAGE_CHARS]
