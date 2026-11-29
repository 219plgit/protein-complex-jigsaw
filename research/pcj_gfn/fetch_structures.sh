#!/usr/bin/env bash
# Downloads the structures read by research/pcj_gfn from the Protein Data Bank into DIR (default: structures).
set -euo pipefail
D="${1:-structures}"; mkdir -p "$D"
for id in 7ARC 7ARD; do curl -fsSL "https://files.rcsb.org/download/${id}.cif" -o "$D/${id}.cif"; done
for id in 1A0R 1IKN 1KF6 1VCB 2AZE 2BQ1 2E9X 2QSP 3FH6 1AJ8; do
  curl -fsSL "https://files.rcsb.org/download/${id}.cif" -o "$D/${id}.cif"
  curl -fsSL "https://files.rcsb.org/download/${id}-assembly1.cif" -o "$D/${id}-assembly1.cif"
done
echo "structures in $D"
