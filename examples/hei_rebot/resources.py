"""Package data and shared workspace assets."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
CONFIGS = PACKAGE / "configs"
FIXTURES = CONFIGS / "fixtures.json"
TEMPLATES = PACKAGE / "visualization" / "templates"
ASSETS = PACKAGE.parents[2] / "_assets"
