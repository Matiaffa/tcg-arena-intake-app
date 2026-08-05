# TCG Arena Intake App

A dedicated local browser application for Pokémon card scanning and review. This repository is intentionally separate from `tcg-arena-theme`.

## Current read-only scope

The prototype currently supports:

- Uploading one JPEG, JPEG-compatible iPhone MPO, PNG, or WebP card image up to 15 MiB.
- EXIF-aware first-frame decoding, multi-scale outer-card detection, perspective correction, conservative rotation, and partial-card deskewing with OpenCV.
- Targeted multilingual Tesseract OCR for title and collector-identifier regions.
- Separate English and Japanese OCR passes with Unicode-safe name extraction, script evidence, and preserved diagnostics.
- Language-specific TCGdex catalog snapshots with schema version 2.
- Complete or selected-scope synchronization without assuming that IDs correspond across languages.
- Bounded concurrent set retrieval, transient-request retries, structural validation, content-addressed snapshots, checksums, and atomic manifest activation.
- Explicit per-language coverage reporting for known records, set-declared missing cards, incomplete sets, and missing reference images.
- Read-only fallback to the original schema-v1 English test cache until schema-v2 catalogs are activated.
- Manifest-aware in-memory indexes over active language catalogs.
- Explainable ranked matching using collector ratios, local identifiers, Unicode name similarity, language evidence, and catalog completeness.
- Up to three meaningful candidates with reliable, review-required, no-match, or catalog-unavailable outcomes.
- TCGdex reference image URLs built from their stored base URLs using the documented `high.png` asset form.

Uploaded images remain in memory for the current request and are not written to disk.

Explicitly excluded:

- Shopify credentials, API calls, or product writes.
- Changes to the `tcg-arena-theme` repository.
- Correct/Incorrect review persistence, which follows in the next milestone.
- Visual image-similarity scoring, which follows after metadata matching is validated with more real cards.

## Requirements

- Python 3.13, managed by `uv`.
- Tesseract with `eng`, `jpn`, and `jpn_vert` language data installed locally.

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

The development English scope remains available:

```bash
uv run tcg-arena-intake-app sync
```

Synchronize the complete English and Japanese operational catalogs with:

```bash
uv run tcg-arena-intake-app sync --configured-languages --scope all
```

The synchronizer performs HTTPS GET requests only. Each validated catalog is written as an immutable content-addressed snapshot under `data/cache/`. A single atomic manifest activates the trusted snapshots:

```text
data/cache/catalog-manifest.json
data/cache/tcgdex-en-all-<checksum>.json
data/cache/tcgdex-ja-all-<checksum>.json
```

The original `data/cache/tcgdex-en.json` schema-v1 cache is left untouched and used only as a temporary read-only fallback. All generated cache data is ignored by Git.

“Full” synchronization means every record currently exposed by that TCGdex language catalog, not guaranteed worldwide completeness. TCGdex may declare more cards in a set than it currently supplies as card records. The app reports those gaps explicitly: available records remain searchable, while absent cards cannot be searched or automatically matched until a catalog source provides them. Missing reference images are tracked separately and do not remove otherwise usable metadata records.

## Scan and match a card

Use the **Scan one Pokémon card** form on the homepage. Each scan runs English and Japanese OCR, then compares the preserved evidence with the active language-specific catalogs. A high score is an explainable evidence score, not a statistical probability, and every result remains review-first.

The JSON API accepts the same multipart field:

```bash
curl -F "image=@card.jpg" http://127.0.0.1:8000/api/scan
```

## Local endpoints

- `GET /api/health`
- `GET /api/catalog/status`
- `POST /api/catalog/sync`
- `POST /api/scan`
- `POST /scan`

## Matching safety

- Exact collector ratios use the card local ID plus the set's official printed denominator.
- Numeric leading zeroes are normalized for comparison but preserved for display.
- Alphanumeric and symbolic local IDs remain searchable.
- Language-specific IDs are never assumed to represent the same card across catalogs.
- Missing or incomplete TCGdex records are never fabricated, and incomplete records cannot produce an automatic reliable outcome.
- The app returns fewer than three candidates when fewer than three records reach the minimum evidence threshold.
- Clear title and collector-number regions produce the strongest metadata matches. A deliberately cut-off card can still be suggested from its visible name, but exact-printing ambiguity remains a manual-review outcome until visual-reference matching is added.

## Development checks

```bash
uv run ruff check .
uv run pytest
```
