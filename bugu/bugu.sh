#!/bin/sh
set -e

lualatex -interaction=nonstopmode -halt-on-error bugu.tex
biber bugu
lualatex -interaction=nonstopmode -halt-on-error bugu.tex
lualatex -interaction=nonstopmode -halt-on-error bugu.tex
