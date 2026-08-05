from __future__ import annotations

from datetime import UTC, datetime

from tcg_arena_intake_app import cli
from tcg_arena_intake_app.models import CatalogManifest, CatalogStatus


def test_serve_defaults_to_loopback(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(app: str, **kwargs: object) -> None:
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    cli.main(["serve"])

    assert captured == {
        "app": "tcg_arena_intake_app.app:app",
        "host": "127.0.0.1",
        "port": 8000,
        "reload": False,
    }


def test_sync_defaults_to_english_selected_scope(monkeypatch, capsys) -> None:
    captured: dict[str, object] = {}

    async def fake_sync(**kwargs: object) -> CatalogManifest:
        captured.update(kwargs)
        return CatalogManifest(activated_at=datetime(2026, 8, 5, tzinfo=UTC), snapshots={})

    monkeypatch.setattr(cli, "synchronize_catalogs", fake_sync)
    monkeypatch.setattr(
        cli,
        "catalog_status",
        lambda *_args, **_kwargs: CatalogStatus(
            available=False,
            cache_path="manifest.json",
        ),
    )

    cli.main(["sync"])

    assert captured["languages"] == ("en",)
    assert captured["scope"] == "selected"
    assert captured["concurrency"] == 4
    assert '"available": false' in capsys.readouterr().out


def test_sync_configured_languages_with_all_scope(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def fake_sync(**kwargs: object) -> CatalogManifest:
        captured.update(kwargs)
        return CatalogManifest(activated_at=datetime(2026, 8, 5, tzinfo=UTC), snapshots={})

    monkeypatch.setattr(cli, "synchronize_catalogs", fake_sync)
    monkeypatch.setattr(
        cli,
        "catalog_status",
        lambda *_args, **_kwargs: CatalogStatus(
            available=False,
            cache_path="manifest.json",
        ),
    )

    cli.main(["sync", "--configured-languages", "--scope", "all", "--concurrency", "2"])

    assert captured["languages"] == ("en", "ja")
    assert captured["scope"] == "all"
    assert captured["concurrency"] == 2
