"""
Etapa 2 - Recuperação com as features originais (linha "Original Features" da Tabela 5).

    python 02_avaliar_recuperacao.py --base bbcnews
    python 02_avaliar_recuperacao.py --base wos5736

Cada documento é usado como consulta. Os vizinhos são ordenados pelo cosseno, como na
build_ranked_lists do Thiago. As métricas seguem a seção 2.3.2 da dissertação:
P@2, P@4, P@16 e MAP até a profundidade 1000, com o AP dividido pelo tamanho da classe.

Duas convenções são calculadas, porque a dissertação não diz qual foi usada:
    com_consulta  a própria consulta ocupa a 1a posição da lista (e conta como acerto);
                  AP dividido pelo tamanho da classe, consulta incluída
    sem_consulta  a consulta fica fora da lista;
                  AP dividido pelo tamanho da classe menos a consulta
A convenção que reproduz a Tabela 5 é a que o Thiago usou na avaliação.

Saída: resultados/recuperacao_<base>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ENCODERS = ["mcontriever", "distilroberta", "minilm"]
KS = [2, 4, 16]
PROFUNDIDADE_MAP = 1000

# Tabela 5 da dissertação, linha "Original Features": P@2, P@4, P@16, MAP
TABELA_5 = {
    "bbcnews": {
        "mcontriever": [0.9330, 0.8869, 0.8333, 0.5176],
        "distilroberta": [0.9258, 0.8840, 0.8344, 0.5396],
        "minilm": [0.9222, 0.8758, 0.8209, 0.5236],
    },
    "wos5736": {
        "mcontriever": [0.8499, 0.7595, 0.6439, 0.2753],
        "distilroberta": [0.8479, 0.7522, 0.6504, 0.3481],
        "minilm": [0.8489, 0.7555, 0.6491, 0.3469],
    },
}


def listas_por_cosseno(X: np.ndarray, profundidade: int, com_consulta: bool) -> np.ndarray:
    """Índices dos `profundidade` vizinhos mais parecidos de cada documento, em ordem."""
    X = X.astype(np.float32)
    normas = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(normas == 0, 1.0, normas)
    S = X @ X.T
    # Garante a posição da própria consulta mesmo se houver documentos idênticos.
    np.fill_diagonal(S, np.inf if com_consulta else -np.inf)
    cand = np.argpartition(-S, profundidade - 1, axis=1)[:, :profundidade]
    ordem = np.argsort(-np.take_along_axis(S, cand, axis=1), axis=1, kind="stable")
    return np.take_along_axis(cand, ordem, axis=1)


def metricas(listas: np.ndarray, rotulos: np.ndarray, com_consulta: bool) -> dict:
    rel = rotulos[listas] == rotulos[:, None]                  # acerto em cada posição
    res = {f"P@{k}": rel[:, :k].mean(axis=1).mean() for k in KS}
    tam_classe = np.bincount(rotulos)[rotulos].astype(np.float64)
    if not com_consulta:
        tam_classe -= 1
    prec = np.cumsum(rel, axis=1) / np.arange(1, rel.shape[1] + 1)   # P@i
    ap = (prec * rel).sum(axis=1) / np.maximum(tam_classe, 1)
    res["MAP"] = ap.mean()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--features", default=Path("features"), type=Path)
    ap.add_argument("--saida", default=Path("resultados"), type=Path)
    args = ap.parse_args()

    pasta = args.features / args.base
    rotulos = np.load(pasta / "rotulos.npy")
    ref = TABELA_5.get(args.base, {})
    linhas = []
    for enc in ENCODERS:
        arq = pasta / f"{enc}.npy"
        if not arq.exists():
            print(f"[{enc}] {arq} não encontrado, pulando")
            continue
        X = np.load(arq)
        for com_consulta in (True, False):
            prof = min(PROFUNDIDADE_MAP, len(X) - (0 if com_consulta else 1))
            m = metricas(listas_por_cosseno(X, prof, com_consulta), rotulos, com_consulta)
            linha = {"encoder": enc, "convencao": "com_consulta" if com_consulta else "sem_consulta"}
            linha.update({k: round(float(v), 4) for k, v in m.items()})
            if enc in ref:
                linha.update({f"tabela_{k}": v for k, v in zip(["P@2", "P@4", "P@16", "MAP"], ref[enc])})
                linha["maior_diferenca"] = round(max(
                    abs(linha[k] - linha[f"tabela_{k}"]) for k in ["P@2", "P@4", "P@16", "MAP"]), 4)
            linhas.append(linha)

    if not linhas:
        raise SystemExit("Nenhuma feature encontrada. Rode antes o 01_extrair_features.py.")
    df = pd.DataFrame(linhas)
    args.saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida / f"recuperacao_{args.base}.csv", index=False)

    pd.set_option("display.width", 200)
    print(df[["encoder", "convencao", "P@2", "P@4", "P@16", "MAP"]
             + (["maior_diferenca"] if "maior_diferenca" in df else [])].to_string(index=False))
    if ref:
        print("\nValores da Tabela 5 (Original Features):")
        for enc, v in ref.items():
            print(f"  {enc:14s} P@2={v[0]:.4f}  P@4={v[1]:.4f}  P@16={v[2]:.4f}  MAP={v[3]:.4f}")


if __name__ == "__main__":
    main()
