"""
Etapa 1 - Gera as features SBERT de uma base com a função do Thiago
(maretopic.embeddings.encode_sbert), sem alterar nada nela.

    python scripts/01_extrair_features.py --base bbcnews --csv dados/bbcnews.csv
    python scripts/01_extrair_features.py --base wos5736 --csv dados/wos5736.csv

(a partir da raiz do repositório)

Saída em features/<base>/:
    mcontriever.npy, distilroberta.npy, minilm.npy   vetores (N x D), na ordem do CSV
    rotulos.npy                                       rótulo de cada documento (inteiro)
    classes.txt                                       nome da classe de cada inteiro
    registro.json                                     por encoder: tempo, max_seq_length,
                                                      hash dos textos, hash do CSV e versões dos pacotes
                                                      no momento em que os vetores foram gerados

Se um .npy já existir, a encode_sbert o carrega em vez de gerar de novo. Antes disso o
script confere se o hash dos textos guardado no registro.json é o mesmo dos textos do CSV
atual; se não for (ou se não houver registro), ele para, em vez de reaproveitar vetores de
outra versão dos dados.
"""
import argparse
import hashlib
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


def hash_textos(textos):
    """SHA-256 da lista de textos, na ordem. Só o texto entra (é o que a encode_sbert vê):
    mudar ids ou rótulos no CSV não invalida os vetores; mudar um caractere de um texto,
    a ordem ou o número de documentos, sim."""
    h = hashlib.sha256()
    for t in textos:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def hash_arquivo(caminho):
    """SHA-256 do arquivo CSV inteiro, byte a byte. Fica no registro só para rastrear de qual
    CSV os vetores vieram; a conferência antes de reaproveitar um .npy usa o hash dos textos,
    porque mudar só ids ou rótulos no CSV não muda os vetores."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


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

    for nome in args.encoders:
        if nome not in ENCODERS:
            raise SystemExit(f"Encoder desconhecido: {nome}. Opções: {', '.join(ENCODERS)}")

    pasta = args.saida / args.base
    pasta.mkdir(parents=True, exist_ok=True)
    hash_atual = hash_textos(textos)
    hash_csv = hash_arquivo(args.csv)
    print(f"[{args.base}] {len(textos)} documentos, {len(classes)} classes, "
          f"hash dos textos {hash_atual[:12]}, hash do CSV {hash_csv[:12]}")

    arq_registro = pasta / "registro.json"
    anteriores = {}
    if arq_registro.exists():
        anteriores = json.loads(arq_registro.read_text(encoding="utf-8")).get("encoders", {})

    # Todas as conferências vêm antes de gravar qualquer coisa: se o script parar aqui,
    # rotulos.npy e registro.json continuam os da execução anterior, coerentes entre si.
    for nome in args.encoders:
        arq = pasta / f"{nome}.npy"
        if arq.exists():
            hash_salvo = anteriores.get(nome, {}).get("hash_textos")
            if hash_salvo != hash_atual:
                motivo = ("o registro.json não diz de quais textos ele veio" if hash_salvo is None
                          else f"ele foi gerado de outros textos (hash {hash_salvo[:12]})")
                raise SystemExit(f"{arq} já existe, mas {motivo}. "
                                 "Apague o .npy e rode de novo.")

    registro = {"base": args.base, "csv": str(args.csv), "n_documentos": len(textos),
                "n_classes": len(classes), "hash_textos": hash_atual, "hash_csv": hash_csv,
                "encoders": dict(anteriores)}
    def salvar_registro():
        # salvo depois de cada encoder: se um encoder falhar, os .npy já gerados
        # continuam com o hash registrado e podem ser reaproveitados
        with open(arq_registro, "w", encoding="utf-8") as f:
            json.dump(registro, f, indent=2, ensure_ascii=False)

    # rotulos.npy e o hash do topo do registro são gravados juntos: o 02 usa esse hash
    # para conferir que cada .npy veio dos mesmos textos que os rótulos.
    np.save(pasta / "rotulos.npy", rotulos)
    (pasta / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    salvar_registro()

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
                                      "segundos": round(dt, 1), "max_seq_length": max_len,
                                      "hash_textos": hash_atual, "hash_csv": hash_csv,
                                      "versoes": versoes()}
        print(f"  forma {emb.shape}, {dt:.0f} s, max_seq_length = {max_len}")
        salvar_registro()

    salvar_registro()
    print(f"\nRegistro salvo em {arq_registro}")


if __name__ == "__main__":
    main()
