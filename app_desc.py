import json
import logging
import os
import re
import sys
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from bookmark_common import all_bookmarks, auth_headers, page_text, require_setting

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("bookmark-desc")

BOILERPLATE = re.compile(
    r"^(?:this|the)\s+(?:web\s?)?(?:page|article|site|website|post|blog post|link|guide|tutorial|document|resource)\s+"
    r"(?:is\s+(?:about\s+|an?\s+)?|(?:describes|explains|summari[sz]es|discusses|covers|provides|offers|"
    r"presents|shows|details|outlines|introduces)\s+)(?:that\s+)?",
    re.I,
)


def chat(
    client: httpx.Client,
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    url: str,
) -> str:
    log.info("Sending chat request to llama server for URL %s (model=%s)", url, model)
    response = client.post(
        f"{base_url}/chat/completions",
        headers=auth_headers(api_key, "Bearer"),
        json={
            "model": model,
            "temperature": 0.4,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=180,
    )
    response.raise_for_status()
    log.info(
        "Received successful chat response from llama server for URL %s (HTTP %d)",
        url,
        response.status_code,
    )
    content = response.json()["choices"][0]["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Chat model returned no text content")
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


def clean_description(description: str) -> str:
    original = description.strip()
    stripped = BOILERPLATE.sub("", original, count=1)
    if stripped and stripped != original:
        return stripped[0].upper() + stripped[1:]
    return stripped


def enrich(
    client: httpx.Client,
    base_url: str,
    model: str,
    api_key: str,
    bookmark: dict,
    text: str,
) -> tuple[str, str]:
    current_title = (bookmark.get("title") or bookmark.get("website_title") or "").strip()
    current_description = (bookmark.get("description") or "").strip()
    output = chat(
        client,
        base_url,
        model,
        api_key,
        "You are cataloguing a bookmark. Return exactly one valid JSON object and nothing else: "
        "no markdown fences, comments, or explanatory text. The object must have exactly two "
        "properties, \"title\" and \"summary\", and both values must be JSON strings. Use double "
        "quotes for all property names and string values, escape any quotes or backslashes inside "
        "strings, and do not include trailing commas. Ensure the complete response can be parsed "
        "by a standard JSON parser.\n"
        'Example format: {"title": "A concise title", "summary": "A useful summary."}\n\n'
        "Title: concise and descriptive, max 12 words.\n"
        "Summary: 2-3 plain sentences on what the content actually covers and why it is useful. "
        "Start with the subject or key takeaway. Never open with 'This page', 'This article', "
        "'This site', 'The page', 'This post' or 'This link'. Vary the opening; do not use a fixed template.\n\n"
        f"URL: {bookmark['url']}\nExisting title: {current_title or '(none)'}\n\n"
        f"Page text:\n{text or '(page could not be fetched; infer a title from the URL only)'}",
        bookmark["url"],
    )
    match = re.search(r"\{.*\}", output, re.S)
    if not match:
        raise ValueError("Chat model response did not contain a JSON object")
    data = json.loads(match.group(0), strict=False)
    if not isinstance(data, dict):
        raise ValueError("Chat model response JSON was not an object")

    title = current_title or str(data.get("title", "")).strip() or urlparse(bookmark["url"]).netloc
    summary = clean_description(str(data.get("summary", "")))
    description = current_description or (summary if text else "")
    return title, description


def run() -> int:
    linkding_url = require_setting("LINKDING_URL").rstrip("/")
    linkding_token = require_setting("LINKDING_TOKEN")
    chat_url = os.environ.get("CHAT_BASE_URL", "http://localhost:8080/v1").rstrip("/")
    chat_model = require_setting("CHAT_MODEL")
    chat_key = os.environ.get("CHAT_API_KEY", "").strip()

    updated = skipped = failed = 0
    failed_bookmarks: list[str] = []
    with httpx.Client(timeout=30) as client:
        bookmarks = list(all_bookmarks(client, linkding_url, linkding_token))
        total = len(bookmarks)
        for progress, bookmark in enumerate(bookmarks, start=1):
            bookmark_id = bookmark.get("id")
            url = bookmark.get("url", "")
            title = (bookmark.get("title") or bookmark.get("website_title") or "").strip()
            description = (bookmark.get("description") or "").strip()
            log.info("Linkding fetch OK; fetched bookmark URL: %s", url)
            if title and description:
                skipped += 1
                log.info("Skipping bookmark with existing title and description: %s", url)
            else:
                try:
                    text = page_text(client, url)
                    original_description = description
                    title, description = enrich(
                        client, chat_url, chat_model, chat_key, bookmark, text
                    )
                    response = client.patch(
                        f"{linkding_url}/api/bookmarks/{bookmark_id}/",
                        headers=auth_headers(linkding_token, "Token"),
                        json={"title": title, "description": description},
                    )
                    response.raise_for_status()
                    updated += 1
                    if description and description != original_description:
                        log.info("Updated description in Linkding for URL: %s", url)
                    log.info("Updated bookmark %s: %s", bookmark_id, url)
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                    failed += 1
                    failed_bookmarks.append(
                        f"{url} (id={bookmark_id}): {type(error).__name__}: {error}"
                    )
                    log.exception(
                        "Could not enrich bookmark %s (%s): %s",
                        bookmark_id,
                        url,
                        error,
                    )

            log.info("Progress: %d/%d bookmarks done", progress, total)

    log.info(
        "Description pass complete: %d updated, %d already complete, %d failed",
        updated,
        skipped,
        failed,
    )
    if failed_bookmarks:
        log.info("Failed bookmarks:\n%s", "\n".join(failed_bookmarks))
    else:
        log.info("Failed bookmarks: none")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (httpx.HTTPError, ValueError) as error:
        log.error("%s", error)
        sys.exit(1)
