"""
Etapa 0 - Converte uma base para o formato único usado pelos scripts seguintes:
um CSV com as colunas  id, texto, rotulo  (um documento por linha).

Dois formatos de entrada são aceitos:

1) Uma pasta por classe, um .txt por documento (formato original do BBCNews):
       python scripts/00_preparar_dados.py pastas --pasta raw/bbc --saida dados/bbcnews.csv

2) Um arquivo com um texto por linha e outro com um rótulo por linha
   (formato do WOS original, X.txt e Y.txt, e de várias bases do servidor da UFMG):
       python scripts/00_preparar_dados.py linhas --textos raw/wos5736/texts.txt \\
           --rotulos raw/wos5736/score.txt --saida dados/wos5736.csv

A ordem dos documentos é fixa (classes e arquivos em ordem alfabética no formato 1;
ordem das linhas no formato 2), para que as listas ranqueadas possam ser comparadas
com as do Thiago depois.
"""
import argparse
from pathlib import Path

import pandas as pd


def ler_texto(caminho: Path) -> str:
    dados = caminho.read_bytes()
    try:
        return dados.decode("utf-8")
    except UnicodeDecodeError:
        return dados.decode("latin-1")


def de_pastas(pasta: Path) -> pd.DataFrame:
    linhas = []
    for pasta_classe in sorted(p for p in pasta.iterdir() if p.is_dir()):
        for arq in sorted(pasta_classe.glob("*.txt")):
            linhas.append({
                "id": f"{pasta_classe.name}_{arq.stem}",
                "texto": ler_texto(arq).strip(),
                "rotulo": pasta_classe.name,
            })
    return pd.DataFrame(linhas)


def separar_linhas(texto: str) -> list[str]:
    r"""Separa só em quebras de linha de verdade (\n, \r\n ou \r).

    A splitlines() também quebra em \x0b, \x0c (form feed), \x1c-\x1e, \x85, \u2028 e
    \u2029. O \x85 aparece quando um texto em Windows-1252 ("…") é lido como latin-1.
    Um desses caracteres dentro de um documento o partiria em dois, e a contagem de
    textos deixaria de bater com a de rótulos.
    """
    return texto.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def de_linhas(arq_textos: Path, arq_rotulos: Path) -> pd.DataFrame:
    textos = separar_linhas(ler_texto(arq_textos))
    rotulos = separar_linhas(ler_texto(arq_rotulos))
    # descarta uma linha vazia no fim de cada arquivo, se houver
    while textos and not textos[-1].strip():
        textos.pop()
    while rotulos and not rotulos[-1].strip():
        rotulos.pop()
    if len(textos) != len(rotulos):
        raise SystemExit(f"Número de linhas diferente: {len(textos)} textos e {len(rotulos)} rótulos.")
    return pd.DataFrame({
        "id": range(len(textos)),
        "texto": [t.strip() for t in textos],
        "rotulo": [r.strip() for r in rotulos],
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="formato", required=True)
    a = sub.add_parser("pastas")
    a.add_argument("--pasta", required=True, type=Path)
    a.add_argument("--saida", required=True, type=Path)
    b = sub.add_parser("linhas")
    b.add_argument("--textos", required=True, type=Path)
    b.add_argument("--rotulos", required=True, type=Path)
    b.add_argument("--saida", required=True, type=Path)
    args = ap.parse_args()

    df = de_pastas(args.pasta) if args.formato == "pastas" else de_linhas(args.textos, args.rotulos)
    if df.empty:
        raise SystemExit("Nenhum documento encontrado.")

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False)

    print(f"{len(df)} documentos, {df.rotulo.nunique()} classes -> {args.saida}")
    print("Documentos por classe:")
    print(df.rotulo.value_counts().sort_index().to_string())
    print(f"Textos repetidos (cópias exatas além da primeira): {int(df.texto.duplicated().sum())}")
    print("\nInício do primeiro documento:")
    print(df.texto.iloc[0][:300])


if __name__ == "__main__":
    main()
