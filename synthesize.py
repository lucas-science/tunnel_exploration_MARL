from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.synthesis.catalog import CatalogError, catalog, differing_params
from src.synthesis.data import DataError
from src.synthesis.figures import draw
from src.synthesis.metrics import MetricError
from src.synthesis.report import write_sources, write_table
from src.synthesis.spec import SpecError, load_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="synthèse inter-expériences décrite par un synthesis.yaml")
    parser.add_argument("folder", nargs="?", type=Path, help="dossier research/resultats/<slug> contenant synthesis.yaml")
    parser.add_argument("--list", action="store_true", help="liste les expériences de runs/ et leurs paramètres")
    args = parser.parse_args()
    if not args.list and args.folder is None:
        parser.error("donner un dossier de synthèse ou --list")
    return args


def list_experiments() -> None:
    experiments = catalog()
    differing = differing_params(experiments)
    header = ["experiment", "kind", "runs", "evaluated", *differing]
    rows = [[e.name, e.kind, str(len(e.runs)), "yes" if e.evaluated else "NO",
             *(str(e.params.get(k, "")) if e.kind == "rl" else "" for k in differing)] for e in experiments]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def synthesize(folder: Path) -> None:
    spec = load_spec(folder)
    outputs = []
    if spec.figures:
        (folder / "figures").mkdir(exist_ok=True)
    for figure in spec.figures:
        outputs += draw(spec, figure, folder / "figures")
    if spec.tables:
        (folder / "tables").mkdir(exist_ok=True)
    for table in spec.tables:
        outputs += write_table(spec, table, folder / "tables")
    sources = write_sources(spec, [p.with_suffix(".png") if p.suffix == "" else p for p in outputs],
                            f"python -m synthesize {folder}")
    for path in [*outputs, sources]:
        print(path.with_suffix(".png") if path.suffix == "" else path)


def main() -> None:
    args = parse_args()
    try:
        list_experiments() if args.list else synthesize(args.folder)
    except (CatalogError, DataError, MetricError, SpecError) as error:
        sys.exit(f"erreur : {error}")


if __name__ == "__main__":
    main()
