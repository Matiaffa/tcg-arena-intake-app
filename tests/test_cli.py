from __future__ import annotations

from tcg_arena_intake_app import cli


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
