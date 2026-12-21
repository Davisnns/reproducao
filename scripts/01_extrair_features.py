"""
Etapa 1 - Gera as features SBERT de uma base com a função do Thiago
(maretopic.embeddings.encode_sbert), sem alterar nada nela.

    python 01_extrair_features.py --base bbcnews --csv dados/bbcnews.csv
    python 01_extrair_features.py --base wos5736 --csv dados/wos5736.csv

Saída em features/<base>/:
    mcontriever.npy, distilroberta.npy, minilm.npy   vetores (N x D), na ordem do CSV
    rotulos.npy                                       rótulo de cada documento (inteiro)
    classes.txt                                       nome da classe de cada inteiro
    registro.json                                     tempos, max_seq_length e versões

Se um .npy já existir, a encode_sbert o carrega em vez de gerar de novo.
"""
import argparse
import json
import platform
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

import maretopic.embeddings as me
from maretopic.embeddings import encode_sbert

# Os três encoders do capítulo 5 (seção 4.2.2 da dissertação).
ENCODERS = {
    "mcontriever": "nthakur/mcontriever-base-msmarco",
    "distilroberta": "sentence-transformers/all-distilroberta-v1",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}

PACOTES = ["numpy", "scikit-learn", "torch", "transformers", "sentence-transformers",
           "maretopic", "interpretable-embeddings", "pandas"]


def versoes():
    v = {"python": platform.python_version()}
    for p in PACOTES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--saida", default=Path("features"), type=Path)
    ap.add_argument("--encoders", nargs="*", default=list(ENCODERS),
                    help="subconjunto de: " + ", ".join(ENCODERS))
    args = ap.parse_args()

    df = pd.read_csv(args.csv, keep_default_na=False)
    textos = df["texto"].astype(str).tolist()
    classes = sorted(df["rotulo"].astype(str).unique())
    rotulos = df["rotulo"].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()

    pasta = args.saida / args.base
    pasta.mkdir(parents=True, exist_ok=True)
    np.save(pasta / "rotulos.npy", rotulos)
    (pasta / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    print(f"[{args.base}] {len(textos)} documentos, {len(classes)} classes")

    arq_registro = pasta / "registro.json"
    anteriores = {}
    if arq_registro.exists():
        anteriores = json.loads(arq_registro.read_text(encoding="utf-8")).get("encoders", {})
    registro = {"base": args.base, "n_documentos": len(textos), "n_classes": len(classes),
                "versoes": versoes(), "encoders": dict(anteriores)}
    for nome in args.encoders:
        modelo = ENCODERS[nome]
        print(f"\n[{args.base}] {nome} ({modelo})")
        arq = pasta / f"{nome}.npy"
        ja_existia = arq.exists()
        t0 = time.time()
        emb = encode_sbert(textos, model_name=modelo, cache_path=arq)
        dt = time.time() - t0
        if len(emb) != len(textos):
            raise SystemExit(f"{arq} tem {len(emb)} vetores, mas o CSV tem {len(textos)} documentos. "
                             "Apague o .npy antigo e rode de novo.")
        if ja_existia:
            print(f"  {arq} já existia, carregado sem gerar de novo")
            continue
        # max_seq_length só é conhecido se o modelo foi carregado nesta execução
        # (se o .npy já existia, o modelo nem é baixado)
        carregado = me._SBERT_CACHE.get(modelo)
        max_len = int(carregado.max_seq_length) if carregado is not None else None
        registro["encoders"][nome] = {"modelo": modelo, "forma": list(emb.shape),
                                      "segundos": round(dt, 1), "max_seq_length": max_len}
        print(f"  forma {emb.shape}, {dt:.0f} s, max_seq_length = {max_len}")

    with open(arq_registro, "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    print(f"\nRegistro salvo em {arq_registro}")


if __name__ == "__main__":
    main()
