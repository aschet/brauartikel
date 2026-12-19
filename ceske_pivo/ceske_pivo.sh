#!/bin/sh
set -e

lualatex ceske_pivo.tex
biber ceske_pivo
lualatex ceske_pivo.tex
lualatex ceske_pivo.tex
