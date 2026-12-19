#!/bin/sh
set -e

lualatex -interaction=nonstopmode -halt-on-error bitterness-ratio.tex
biber bitterness-ratio
lualatex -interaction=nonstopmode -halt-on-error bitterness-ratio.tex
lualatex -interaction=nonstopmode -halt-on-error bitterness-ratio.tex
