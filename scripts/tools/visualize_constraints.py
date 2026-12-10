"""
Write the induced relation constraints of a pipeline run as a single self-contained, searchable HTML file.

The page is built by src/ontodisco/graph/constraints_viz.py; this script only loads the
run (type_dedup, relation_dedup, constraints) and writes the file. No server, no external JS/CSS -- open the
output file directly in a browser.

Usage:
    # Uses the most recent run_<n> under <output-dir>/checkpoints/
    python -m scripts.tools.visualize_constraints --output-dir output/runs/pt_aneel

    # Pin a specific run and choose the output file
    python -m scripts.tools.visualize_constraints --output-dir output/runs/pt_aneel --run 3 --out output/runs/pt_aneel/viz.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.ontodisco.core import checkpoints
from src.ontodisco.graph.constraints_viz import build_groups, render_html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True,
                        help="Pipeline output_dir containing checkpoints/ (e.g. output/runs/pt_aneel)")
    parser.add_argument("--run", type=int, default=None, help="Run number under checkpoints/run_<n> (default: most recent)")
    parser.add_argument("--out", default=None, help="Path to write the HTML file (default: <output-dir>/constraints_viz.html)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    out_path = Path(args.out) if args.out else output_dir / "constraints_viz.html"
    run_dir = checkpoints.find_run(output_dir, args.run)

    type_vocab = checkpoints.load(run_dir, "type_dedup")
    relation_vocab = checkpoints.load(run_dir, "relation_dedup")
    constraints = checkpoints.load(run_dir, "constraints")

    groups = build_groups(constraints, relation_vocab, type_vocab)
    out_path.write_text(render_html(groups), encoding="utf-8")
    print(f"Wrote {out_path} ({len(groups)} relations, {len(constraints)} constraints, from {run_dir}, open it directly in a browser)")


if __name__ == "__main__":
    from src.ontodisco.logging_config import configure_logging
    configure_logging()
    main()
