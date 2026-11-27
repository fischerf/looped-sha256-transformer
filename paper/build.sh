#!/bin/sh
# Build the paper inside the WSL instance (see README.md). Output: paper/build/main.pdf
set -e
cd "$(dirname "$0")"
latexmk -interaction=nonstopmode -halt-on-error "$@"
