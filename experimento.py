"""
Trabalho 2 de IC - Modalidade A (evolução do Trabalho 1, classificação)
Online Shoppers Purchasing Intention (UCI): prever se a sessão termina em compra.

Em relação ao Trabalho 1:
  - terceiro classificador: Perceptron Multicamadas (MLP)
  - hiperparâmetros dos 3 modelos otimizados por Algoritmo Genético (ag.py),
    no lugar da busca em grade
  - validação cruzada ANINHADA estratificada no lugar da divisão única 80/20:
      laço externo StratifiedKFold(5) -> métricas com média ± desvio
      laço interno StratifiedKFold(3) -> aptidão do AG (F1 médio)
  - desbalanceamento: peso balanceado por classe nos três modelos

Uso:  python experimento.py            (execução completa)
      python experimento.py --rapido   (teste rápido: amostra e AG pequenos)
      python experimento.py --busca-aleatoria   (referência: busca aleatória, mesmo orçamento)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")        # evita disputa de threads entre
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # os processos paralelos do AG

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from ag import algoritmo_genetico

RAPIDO = "--rapido" in sys.argv
SEED = 42
N_JOBS = 8
AG = dict(pop=4, geracoes=2) if RAPIDO else dict(pop=16, geracoes=12)
K_EXT, K_INT = (3, 2) if RAPIDO else (5, 3)
ALEATORIA = "--busca-aleatoria" in sys.argv
if ALEATORIA:   # uma só geração com pop x geracoes indivíduos sorteados = busca aleatória
    AG = dict(pop=AG["pop"] * AG["geracoes"], geracoes=1)

BASE = Path(__file__).parent
SUFIXO = ("_teste" if RAPIDO else "") + ("_busca_aleatoria" if ALEATORIA else "")
FIG = BASE / f"figuras{SUFIXO}"
RES = BASE / f"resultados{SUFIXO}"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 14, "savefig.dpi": 200, "savefig.bbox": "tight"})

# ------------------------------------------------------------ Dados (como no T1)
df = pd.read_csv(BASE / "dados" / "online_shoppers_intention.csv")
n_original = len(df)
df = df.drop_duplicates().reset_index(drop=True)
df["Revenue"] = df["Revenue"].astype(int)
df["Weekend"] = df["Weekend"].astype(int)
if RAPIDO:
    df = df.sample(2500, random_state=SEED).reset_index(drop=True)

NUM = ["Administrative", "Administrative_Duration", "Informational",
       "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
       "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Weekend"]
CAT = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
X, y = df[NUM + CAT], df["Revenue"].values


class MLPBalanceado(MLPClassifier):
    """MLP com peso balanceado por classe (equivale ao class_weight='balanced')."""

    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def preprocessador(num, escala):
    """Escala (log1p + padronização) só para RL e MLP; a árvore não precisa."""
    tr_num = (Pipeline([("log", FunctionTransformer(np.log1p)), ("esc", StandardScaler())])
              if escala else "passthrough")
    return ColumnTransformer([
        ("num", tr_num, num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


# ------------------------------------- Modelos e decodificação dos genes
def dec_rl(g):
    return {"C": float(f"{10 ** (-4 + 6 * g[0]):.3g}")}                    # 1e-4 .. 1e2


def dec_rf(g):
    return {"n_estimators": int(round(50 + g[0] * 450, -1)),               # 50 .. 500
            "max_depth": int(3 + g[1] * 27),                               # 3 .. 30
            "min_samples_leaf": int(1 + g[2] * 29),                        # 1 .. 30
            "max_features": round(float(0.1 + 0.9 * g[3]), 2)}             # 10% .. 100%


def dec_mlp(g):
    n1, n2 = int(8 + g[1] * 120), int(8 + g[2] * 120)                     # 8 .. 128
    return {"hidden_layer_sizes": (n1,) if g[0] < 0.5 else (n1, n2),       # 1 ou 2 camadas
            "alpha": float(f"{10 ** (-5 + 5 * g[3]):.2g}"),                # 1e-5 .. 1
            "learning_rate_init": float(f"{10 ** (-4 + 2 * g[4]):.2g}"),   # 1e-4 .. 1e-2
            "activation": "relu" if g[5] < 0.5 else "tanh"}


def criar(nome, params, num=NUM):
    if nome == "Regressão Logística":
        # o AG busca C (como no T1); no scikit-learn 1.10 o parâmetro equivalente é alpha = 1/C
        clf = LogisticRegression(alpha=1 / params["C"], class_weight="balanced", max_iter=5000)
    elif nome == "Random Forest":
        clf = RandomForestClassifier(**params, class_weight="balanced", random_state=SEED, n_jobs=1)
    else:
        clf = MLPBalanceado(**params, early_stopping=True, max_iter=500, random_state=SEED)
    return Pipeline([("prep", preprocessador(num, nome != "Random Forest")), ("clf", clf)])


MODELOS = {"Regressão Logística": (dec_rl, 1), "Random Forest": (dec_rf, 4), "MLP": (dec_mlp, 6)}
BASELINE = "Baseline (majoritária)"


def metricas(y_true, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(Acurácia=accuracy_score(y_true, pred),
                Precisão=precision_score(y_true, pred, zero_division=0),
                Revocação=recall_score(y_true, pred), F1=f1_score(y_true, pred),
                TaxaFP=fp / (fp + tn), AUC=roc_auc_score(y_true, prob))


# ---------------------------------------- Validação cruzada aninhada
ext = StratifiedKFold(K_EXT, shuffle=True, random_state=SEED)
linhas, historicos, escolhidos = [], [], []
oof_pred = {n: np.zeros(len(y), dtype=int) for n in [BASELINE, *MODELOS]}
oof_prob = {n: np.zeros(len(y)) for n in [BASELINE, *MODELOS]}

for f, (tr, te) in enumerate(ext.split(X, y)):
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y[tr], y[te]
    inter = StratifiedKFold(K_INT, shuffle=True, random_state=SEED + f)

    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    oof_pred[BASELINE][te] = base.predict(X_te)
    oof_prob[BASELINE][te] = base.predict_proba(X_te)[:, 1]
    linhas.append(dict(fold=f, modelo=BASELINE, t_ag=0, t_treino=0,
                       **metricas(y_te, oof_pred[BASELINE][te],
                                  oof_prob[BASELINE][te])))

    for nome, (dec, n_genes) in MODELOS.items():
        def aptidao(params, nome=nome):           # o AG minimiza: aptidão = -F1 médio
            return -cross_val_score(criar(nome, params), X_tr, y_tr, cv=inter,
                                    scoring="f1").mean()

        t0 = time.perf_counter()
        params, apt, hist, n_aval = algoritmo_genetico(
            aptidao, n_genes, dec, **AG, seed=SEED + f, n_jobs=N_JOBS)
        t_ag = time.perf_counter() - t0

        t0 = time.perf_counter()
        modelo = criar(nome, params).fit(X_tr, y_tr)
        t_treino = time.perf_counter() - t0
        oof_pred[nome][te] = modelo.predict(X_te)
        oof_prob[nome][te] = modelo.predict_proba(X_te)[:, 1]

        linhas.append(dict(fold=f, modelo=nome, t_ag=t_ag, t_treino=t_treino,
                           **metricas(y_te, oof_pred[nome][te], oof_prob[nome][te])))
        historicos += [dict(fold=f, modelo=nome, geracao=g,
                            melhor_f1=-h["melhor"], media_f1=-h["media"])
                       for g, h in enumerate(hist)]
        escolhidos.append(dict(fold=f, modelo=nome, f1_interno=-apt, avaliacoes=n_aval,
                               params=json.dumps(params)))
        print(f"fold {f} | {nome:19s} | F1 teste {linhas[-1]['F1']:.3f} | "
              f"AG {t_ag:.0f}s ({n_aval} avaliações) | {params}", flush=True)

        # Ablação (como no T1): mesmos hiperparâmetros, sem PageValues
        sem = [c for c in NUM if c != "PageValues"]
        m_sem = criar(nome, params, sem).fit(X_tr, y_tr)
        linhas.append(dict(fold=f, modelo=f"{nome} (sem PageValues)",
                           t_ag=np.nan, t_treino=np.nan,
                           **metricas(y_te, m_sem.predict(X_te),
                                      m_sem.predict_proba(X_te)[:, 1])))

        if f == K_EXT - 1:   # importância por permutação no último fold externo
            imp = permutation_importance(modelo, X_te, y_te, scoring="f1", n_repeats=10,
                                         random_state=SEED, n_jobs=N_JOBS)
            escolhidos[-1]["importancia"] = json.dumps(
                pd.Series(imp.importances_mean, index=X.columns)
                .sort_values(ascending=False).round(4).head(10).to_dict())

folds = pd.DataFrame(linhas)
folds.to_csv(RES / "metricas_por_fold.csv", index=False)
pd.DataFrame(historicos).to_csv(RES / "historico_ag.csv", index=False)
pd.DataFrame(escolhidos).to_csv(RES / "hiperparametros_escolhidos.csv", index=False)
pd.DataFrame({**{f"pred_{k}": v for k, v in oof_pred.items()},
              **{f"prob_{k}": v for k, v in oof_prob.items()}, "y": y}).to_csv(
    RES / "previsoes_fora_do_fold.csv", index=False)

# ------------------------------------------------------------ Resumo
COLS = ["Acurácia", "Precisão", "Revocação", "F1", "TaxaFP", "AUC", "t_ag", "t_treino"]
resumo = folds.groupby("modelo", sort=False)[COLS].agg(["mean", "std"])
log = [f"Linhas originais: {n_original} | sem duplicatas: {len(df)} | compras: {y.mean():.1%}",
       f"Validação aninhada estratificada {K_EXT}x{K_INT} | AG {AG}",
       "", "=== Média ± desvio nos folds externos ===", resumo.round(3).to_string()]

log += ["", "=== McNemar pareado (previsões fora do fold, todas as sessões) ==="]
pares = [("Regressão Logística", "Random Forest"), ("Regressão Logística", "MLP"),
         ("Random Forest", "MLP")]
for a, b in pares:
    ok_a, ok_b = oof_pred[a] == y, oof_pred[b] == y
    n01, n10 = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    est = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = chi2.sf(est, 1)
    log.append(f"{a} x {b}: {a} acerta e {b} erra = {n01} | o contrário = {n10} | "
               f"p = {p:.2e} (Bonferroni: {min(1, 3 * p):.2e}) | exato p = {binomtest(n01, n01 + n10).pvalue:.2e}")

texto = "\n".join(log)
(RES / "resumo.txt").write_text(texto, encoding="utf-8")
print("\n" + texto)

# ------------------------------------------------------------ Figuras
hist = pd.DataFrame(historicos)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, nome in zip(axes, MODELOS):
    for f, h in hist[hist["modelo"] == nome].groupby("fold"):
        ax.plot(h["geracao"], h["melhor_f1"], marker="o", label=f"fold {f}")
    ax.set_title(nome)
    ax.set_xlabel("Geração")
axes[0].set_ylabel("Melhor F1 (validação interna)")
axes[-1].legend()
fig.tight_layout()
plt.savefig(FIG / "ag_convergencia.png")
plt.close()

f1 = folds.pivot(index="fold", columns="modelo", values="F1")[list(MODELOS)]
fig, ax = plt.subplots(figsize=(6.5, 4))
for _, linha in f1.iterrows():
    ax.plot(list(MODELOS), linha.values, "o-", color="gray", alpha=0.7)
ax.plot(list(MODELOS), f1.mean().values, "s-", color="black", lw=2.5, ms=8, label="média")
ax.set_ylabel("F1 no fold de teste")
ax.set_title(f"F1 nos {K_EXT} folds externos")
ax.legend()
plt.savefig(FIG / "f1_por_fold.png")
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
for nome, cor in zip(MODELOS, ["#4C72B0", "#55A868", "#DD8452"]):
    fpr, tpr, _ = roc_curve(y, oof_prob[nome])
    ax.plot(fpr, tpr, lw=2.5, color=cor, label=f"{nome} ({roc_auc_score(y, oof_prob[nome]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.5)
ax.set_xlabel("Taxa de falsos positivos")
ax.set_ylabel("Revocação")
ax.set_title("Curva ROC (previsões fora do fold)")
ax.legend(loc="lower right", fontsize=12)
plt.savefig(FIG / "roc.png")
plt.close()
print(f"\nFiguras em {FIG.name}/ | resultados em {RES.name}/")
