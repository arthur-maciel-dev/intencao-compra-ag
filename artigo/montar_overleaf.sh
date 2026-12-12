#!/usr/bin/env bash
# Monta artigo_overleaf.zip (pronto para "New Project > Upload Project" no Overleaf)
# com o .tex, o .bib, os arquivos do template SBC, as figuras e o código do apêndice.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf figuras codigo artigo_overleaf.zip
mkdir -p figuras codigo
cp ../figuras/*.png figuras/ 2>/dev/null || echo "aviso: ainda não há figuras em ../figuras"
cp ../ag.py ../experimento.py codigo/
python3 -m zipfile -c artigo_overleaf.zip artigo.tex referencias.bib sbc-template.sty sbc.bst figuras codigo
echo "gerado: $(pwd)/artigo_overleaf.zip"
