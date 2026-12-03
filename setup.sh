#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Criar os diretórios de dados
mkdir -p data/raw data/processed

# Criar o ambiente Conda
conda env create -f environment-dev.yml

printf '\nExecute: conda activate amazon_risk\n'