# TCG Arena Intake App

A dedicated, local, browser-based prototype for Pokémon card scanning and intake. This repository is intentionally separate from `tcg-arena-theme`.

## Approved prototype scope

The first milestone is read-only and local:

- Synchronize and cache English Pokémon card data from TCGdex.
- Initially include the `Mega Evolution` and `Scarlet & Violet` series.
- Expose local health and catalog-status endpoints.
- Provide a local browser page for cache status and manual synchronization.
- Prepare the codebase for later image upload, OpenCV correction, OCR, matching, and Correct/Incorrect review.

Explicitly excluded from this milestone:

- Shopify credentials or configuration.
- Shopify API calls or product writes.
- Changes to the `tcg-arena-theme` repository.
- Card image upload, OCR, matching, or review controls.

## Requirements

- Python 3.13, managed by `uv`.
- Tesseract available on the local system.

## Setup

```bash
uv sync
```

## Run the local app

```bash
uv run tcg-arena-intake-app serve
```

Open `http://127.0.0.1:8000`. The default bind address is loopback-only.

## Synchronize TCGdex

From the browser, use **Synchronize TCGdex**, or run:

```bash
uv run tcg-arena-intake-app sync
```

TCGdex is accessed through HTTPS GET requests only. The normalized cache is written atomically to:

```text
data/cache/tcgdex-en.json
```

The generated cache is intentionally ignored by Git.

## Local endpoints

- `GET /api/health`
- `GET /api/catalog/status`
- `POST /api/catalog/sync`

## Development checks

```bash
uv run ruff check .
uv run pytest
```
