"""SAbR: structure-based antibody renumbering."""

from importlib.metadata import PackageNotFoundError, version

from sabr.api import renumber_structure

try:
    __version__ = version("sabr-kit")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "renumber_structure"]
