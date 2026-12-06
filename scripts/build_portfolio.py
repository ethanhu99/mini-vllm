"""Build the static MiniVLLM portfolio from the live console's assets."""

import argparse
from pathlib import Path
from shutil import copytree

SOURCE = Path(__file__).resolve().parents[1] / "api" / "demo"
LIVE = 'data-mode="live" data-view="playground"'
PORTFOLIO = 'data-mode="portfolio" data-view="engine"'


def build(destination: Path) -> None:
    entry = (SOURCE / "index.html").read_text(encoding="utf-8")
    if entry.count(LIVE) != 1:
        raise ValueError("The live demo entry point is missing its mode marker.")
    copytree(SOURCE, destination)
    entry = entry.replace(LIVE, PORTFOLIO)
    entry = entry.replace('data-live-only aria-current="page"', "data-live-only")
    entry = entry.replace('data-view-link="engine"', 'data-view-link="engine" aria-current="page"')
    entry = entry.replace("MiniVLLM · Inference Console", "MiniVLLM · Inference Engine")
    (destination / "index.html").write_text(entry, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for the static site")
    build(parser.parse_args().destination)


if __name__ == "__main__":
    main()
