"""Reproduce the four final manuscript figures from the shipped frozen inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


FIGURES = ("figure7", "figure11", "geometry", "tradeoff")
DATA_ROOT = Path(__file__).resolve().parents[3] / "reproduction" / "figures"


def verify_inputs(folder: Path) -> dict:
    """Reject a modified or incomplete release before rendering anything."""
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["inputs_sha256"].items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing released figure input: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Released figure input checksum mismatch: {path}")
    return manifest


def render_figure(figure: str, output: Path) -> Path:
    """Run one renderer with isolated Matplotlib settings and verified inputs."""
    if figure not in FIGURES:
        raise ValueError(f"Unknown figure: {figure}")
    import matplotlib as mpl

    folder = DATA_ROOT / figure
    verify_inputs(folder)
    name = f"_msc_paper_renderer_{figure}"
    spec = importlib.util.spec_from_file_location(name, folder / "render.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load renderer: {folder}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    destination = Path(output).resolve() / figure
    try:
        # Figures are independent of rendering order and notebook style settings.
        with mpl.rc_context(rc=mpl.rcParamsDefault):
            spec.loader.exec_module(module)
            module.render(destination)
    finally:
        sys.modules.pop(name, None)
    verify_inputs(folder)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", *FIGURES), default="all")
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    selected = FIGURES if args.figure == "all" else (args.figure,)
    for figure in selected:
        destination = render_figure(figure, args.output)
        print(f"{figure}: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
