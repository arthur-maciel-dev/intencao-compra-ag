"""
Algoritmo Genético (AG) com codificação real para otimizar hiperparâmetros.

Cada indivíduo é um vetor de genes em [0, 1]. Uma função `decodificar`,
própria de cada modelo, transforma esse vetor em hiperparâmetros
(ex.: gene 0,5 -> alpha = 10^0). Assim o mesmo AG serve para os 3 modelos.

Operadores:
  - seleção por torneio (k = 3)
  - cruzamento BLX-alfa (alfa = 0,5), com probabilidade p_cruz
  - mutação gaussiana (sigma = 0,1) em cada gene, com probabilidade p_mut
  - elitismo: os `n_elite` melhores passam direto para a próxima geração
A aptidão é minimizada (aqui: -F1 médio na validação cruzada interna).
"""
import numpy as np
from joblib import Parallel, delayed


def algoritmo_genetico(aptidao, n_genes, decodificar, pop=12, geracoes=10,
                       p_cruz=0.9, p_mut=None, sigma=0.1, k_torneio=3,
                       n_elite=2, alfa=0.5, seed=0, n_jobs=-1):
    """Minimiza `aptidao(params)`. Retorna (melhores params, melhor valor, histórico).

    histórico: lista por geração com o melhor e a média da aptidão da população.
    """
    rng = np.random.default_rng(seed)
    p_mut = 1 / n_genes if p_mut is None else p_mut
    cache = {}  # params já avaliados (genes diferentes podem dar os mesmos params)

    def avaliar(populacao):
        params = [decodificar(g) for g in populacao]
        chaves = [repr(sorted(p.items())) for p in params]
        novos = {c: p for c, p in zip(chaves, params) if c not in cache}
        valores = Parallel(n_jobs=n_jobs)(delayed(aptidao)(p) for p in novos.values())
        cache.update(zip(novos, valores))
        return np.array([cache[c] for c in chaves])

    populacao = rng.random((pop, n_genes))
    fit = avaliar(populacao)
    historico = [dict(melhor=fit.min(), media=fit.mean())]

    for _ in range(geracoes - 1):
        ordem = np.argsort(fit)
        filhos = [populacao[i].copy() for i in ordem[:n_elite]]          # elitismo
        while len(filhos) < pop:
            pais = []
            for _ in range(2):                                           # torneio
                cand = rng.choice(pop, k_torneio, replace=False)
                pais.append(populacao[cand[np.argmin(fit[cand])]])
            if rng.random() < p_cruz:                                    # BLX-alfa
                lo, hi = np.minimum(*pais), np.maximum(*pais)
                d = hi - lo
                filho = rng.uniform(lo - alfa * d, hi + alfa * d)
            else:
                filho = pais[0].copy()
            muta = rng.random(n_genes) < p_mut                           # mutação
            filho[muta] += rng.normal(0, sigma, muta.sum())
            filhos.append(np.clip(filho, 0, 1))
        populacao = np.array(filhos)
        fit = avaliar(populacao)
        historico.append(dict(melhor=fit.min(), media=fit.mean()))

    i = int(np.argmin(fit))
    return decodificar(populacao[i]), float(fit[i]), historico, len(cache)


if __name__ == "__main__":
    # Teste rápido: minimizar a função esfera, ótimo em x = 0,3 em todos os genes.
    dec = lambda g: {f"x{i}": round(float(v), 4) for i, v in enumerate(g)}
    f = lambda p: sum((v - 0.3) ** 2 for v in p.values())
    melhor, valor, hist, n = algoritmo_genetico(f, 4, dec, pop=20, geracoes=30,
                                                n_jobs=1)
    print(melhor, f"{valor:.5f}", f"avaliações únicas: {n}")
    print("melhor por geração:", [f"{h['melhor']:.4f}" for h in hist[::5]])
