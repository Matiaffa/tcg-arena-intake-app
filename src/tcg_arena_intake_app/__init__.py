"""TCG Arena card intake prototype."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tcg-arena-intake-app")
except PackageNotFoundError:  # pragma: no cover - editable installs provide metadata
    __version__ = "0.0.0+local"
