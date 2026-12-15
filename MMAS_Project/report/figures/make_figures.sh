#!/usr/bin/env bash
# Re-create the report figures from the BindBeam paper PDF (not committed): bash make_figures.sh BindBeam_12.pdf
# pdftocairo re-renders only the crop window, so nothing outside the figure is carried into the report.
set -euo pipefail
src="${1:-BindBeam_12.pdf}"
crop() { pdftocairo -pdf -f "$2" -l "$2" -x "$3" -y "$4" -W "$5" -H "$6" -paperw "$5" -paperh "$6" "$src" "$1.pdf"; }
crop fig1 1 56 160 500 138    # Fig. 1, page 1
crop fig2 3 314 70 242 168    # Fig. 2, page 3
crop fig3 5 56 68 241 240     # Fig. 3, page 5
