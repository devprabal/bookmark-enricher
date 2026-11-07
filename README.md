# Bookmark enricher

This project has two separate, one-shot steps. Both run locally on the Mac; the
only output to transfer elsewhere is the SQLite database from the second step.

## Setup

1. Copy `.env.example` to `.env`.
2. Set `LINKDING_URL` and `LINKDING_TOKEN`.
3. Configure the relevant llama-server endpoint and model name in `.env`.
4. Run either command from this directory. `uv` installs the project dependencies:

```sh
uv run app_desc.py
```

## 1. Generate missing titles and descriptions

Start the chat model with llama-server's OpenAI-compatible API on
`CHAT_BASE_URL` (default `http://localhost:8080/v1`), then run
`uv run app_desc.py`. The script reads bookmarks from Linkding and updates
bookmarks that have a missing title or description. It keeps existing
non-empty fields. A description is only filled when page text could be fetched.

When the pass completes, stop the chat-model llama-server.

## 2. Build the embedding database

Start the embedding model with llama-server on `EMBED_BASE_URL` (default
`http://localhost:8080/v1`), then run:

```sh
uv run app_embed.py
```

This reads the updated bookmarks, fetches page text for the embedding document,
and creates or incrementally updates `index.db` (or `DB_PATH`). The SQLite file
contains bookmark metadata, an FTS5 table, and normalized float32 embedding
vectors. It is not a running service; stop llama-server after this command and
copy the database file wherever it is needed.

`EMBED_DOC_PREFIX` defaults to `passage:` for embedding models that expect a
document prefix. Set it empty for models that do not. `EMBED_DIM=0` keeps the
full vector; set a positive value to truncate it.

## LLM

I run the following:  

```bash
./llama-server -ngl 99 --port 8080 --no-webui -c 2048 --log-disable --slots --parallel 1 -m ../../../models/Qwen3-4B-Q4_K_M.gguf
```
