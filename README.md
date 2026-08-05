# TCG Arena Intake App

A dedicated, local, browser-based prototype for Pokémon card scanning and intake. This repository is intentionally separate from `tcg-arena-theme`.

## Current read-only scope

The local prototype now supports:

- Synchronizing and caching English Pokémon card data from TCGdex.
- Mega Evolution and Scarlet & Violet catalog data.
- Uploading one JPEG, PNG, or WebP card image up to 15 MiB.
- EXIF-aware decoding for phone photos.
- Recognition of already-cropped card images without unnecessary warping.
- OpenCV four-corner and rounded-border detection, perspective correction, and portrait normalization.
- Targeted Tesseract OCR for the title strip and lower-left collector-number region.
- Upright versus 180-degree orientation comparison when the first pass is inconclusive.
- Card-name hints, collector-number extraction, OCR-garbage rejection, and raw diagnostics.
- Side-by-side original and corrected image previews.

Images are processed in memory for the current request and are not written to disk.

Explicitly excluded:

- Shopify credentials or configuration.
- Shopify API calls or product writes.
- Changes to the `tcg-arena-theme` repository.
- Ranked TCGdex matching and Correct/Incorrect review controls, which are planned next.

## Requirements

- Python 3.13, managed by `uv`.
- Tesseract with English language data installed locally.

## Setup

```bash
uv sync
```

## Run the local app

```bash
uv run tcg-arena-intake-app serve
```

Open `http://127.0.0.1:8000`. The default bind address is loopback-only.

## Scan a card

Use the **Scan one Pokémon card** form on the homepage. Accepted formats are JPEG, PNG, and WebP, with a 15 MiB upload limit.

The JSON API accepts the same multipart field:

```bash
curl -F "image=@card.jpg" http://127.0.0.1:8000/api/scan
```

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
- `POST /api/scan`
- `POST /scan`

## Development checks

```bash
uv run ruff check .
uv run pytest
```
