"""
Figuras do artigo (vírgula decimal) a partir dos resultados salvos por experimento.py.

  figuras/artigo_ag.png      melhor F1 da validação interna por geração do AG
  figuras/artigo_f1_roc.png  F1 por partição externa + curvas ROC (previsões fora do treino)

Uso:  python figuras_artigo.py
"""
import locale
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import roc_auc_score, roc_curve

BASE = Path(__file__).parent
FIG, RES = BASE / "figuras", BASE / "resultados"
locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8")
plt.rcParams.update({"font.size": 13, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.formatter.use_locale": True})
MODELOS = ["Regressão Logística", "Random Forest", "MLP"]
CORES = ["#4C72B0", "#55A868", "#DD8452"]

# 1. Convergência do AG
hist = pd.read_csv(RES / "historico_ag.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, nome in zip(axes, MODELOS):
    for f, h in hist[hist["modelo"] == nome].groupby("fold"):
        ax.plot(h["geracao"], h["melhor_f1"], marker="o", ms=4, label=f"partição {f + 1}")
    ax.set_title(nome)
    ax.set_xlabel("Geração")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("Melhor F1 (validação interna)")
axes[-1].legend(fontsize=10)
fig.tight_layout()
plt.savefig(FIG / "artigo_ag.png")
plt.close()

# 2. F1 por partição externa + ROC
folds = pd.read_csv(RES / "metricas_por_fold.csv")
f1 = folds.pivot(index="fold", columns="modelo", values="F1")[MODELOS]
prev = pd.read_csv(RES / "previsoes_fora_do_fold.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
rot = ["Reg.\nLogística", "Random\nForest", "MLP"]
for _, linha in f1.iterrows():
    a1.plot(rot, linha.values, "o-", color="gray", alpha=0.7)
a1.plot(rot, f1.mean().values, "s-", color="black", lw=2.5, ms=8, label="média")
a1.set_ylabel("F1 na partição de teste")
a1.set_title("F1 nas 5 partições externas")
a1.legend()
for nome, cor in zip(MODELOS, CORES):
    fpr, tpr, _ = roc_curve(prev["y"], prev[f"prob_{nome}"])
    auc = roc_auc_score(prev["y"], prev[f"prob_{nome}"])
    a2.plot(fpr, tpr, lw=2.2, color=cor, label=f"{nome} ({auc:.3f})".replace(".", ","))
a2.plot([0, 1], [0, 1], "k--", lw=1.2)
a2.set_xlabel("Taxa de falsos positivos")
a2.set_ylabel("Revocação")
a2.set_title("Curva ROC (AUC na legenda)")
a2.legend(loc="lower right", fontsize=11)
fig.tight_layout()
plt.savefig(FIG / "artigo_f1_roc.png")
plt.close()
print(f"Figuras em {FIG}")
