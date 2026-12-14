"""
Compara o AG com a busca aleatória de mesmo orçamento (192 configurações por modelo
e partição externa), a partir de resultados/ e resultados_busca_aleatoria/.

Uso: python experimento.py --busca-aleatoria   (gera resultados_busca_aleatoria/)
     python comparar_buscas.py
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
MODELOS = ["Regressão Logística", "Random Forest", "MLP"]


def carrega(pasta, rotulo):
    esc = pd.read_csv(BASE / pasta / "hiperparametros_escolhidos.csv")
    met = pd.read_csv(BASE / pasta / "metricas_por_fold.csv")
    met = met[met["modelo"].isin(MODELOS)][["fold", "modelo", "F1", "AUC", "t_ag"]]
    return esc[["fold", "modelo", "f1_interno", "avaliacoes"]].merge(met).assign(busca=rotulo)


df = pd.concat([carrega("resultados", "AG"),
                carrega("resultados_busca_aleatoria", "Busca aleatória")])
tab = df.groupby(["modelo", "busca"], sort=False)[
    ["f1_interno", "F1", "AUC", "avaliacoes", "t_ag"]].agg(["mean", "std"])

par = df.pivot_table(index=["modelo", "fold"], columns="busca", values=["f1_interno", "F1"])
linhas = []
for m in MODELOS:
    p = par.loc[m]
    d_int = p[("f1_interno", "AG")] - p[("f1_interno", "Busca aleatória")]
    d_ext = p[("F1", "AG")] - p[("F1", "Busca aleatória")]
    linhas.append(f"{m}: AG - aleatória | F1 interno {d_int.mean():+.4f} "
                  f"(AG melhor em {(d_int > 0).sum()}/5) | F1 teste {d_ext.mean():+.4f} "
                  f"± {d_ext.std():.4f} (AG melhor em {(d_ext > 0).sum()}/5)")

texto = "\n".join(["=== Média ± desvio nas 5 partições externas ===", tab.round(4).to_string(),
                   "", "=== Diferenças pareadas por partição ===", *linhas])
(BASE / "resultados_busca_aleatoria" / "comparacao.txt").write_text(texto, encoding="utf-8")
print(texto)
