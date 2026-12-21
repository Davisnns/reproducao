# Reprodução do GRaCE (capítulo 5): etapa 1

Objetivo desta etapa: reproduzir a linha **Original Features** da Tabela 5 da dissertação
(recuperação com os vetores SBERT, antes de qualquer GRaCE). Ela não depende do top_K, do
número de líderes nem da questão do próprio documento nas listas do GRaCE. Se os números
baterem, os dados, os encoders e a avaliação estão iguais aos do Thiago, e só então vale
passar ao GRaCE.

## 1. Ambiente

```bash
python -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install maretopic==1.0.0 interpretable-embeddings==2.0.0 pandas
```

Na primeira execução os três encoders são baixados do HuggingFace. GPU ajuda, mas não é
necessária para estas duas bases.

## 2. Dados

Os scripts leem um CSV com as colunas `id, texto, rotulo`. O `00_preparar_dados.py` gera
esse CSV a partir de dois formatos:

```bash
# uma pasta por classe, um .txt por documento (BBCNews original)
python 00_preparar_dados.py pastas --pasta bbc --saida dados/bbcnews.csv

# um texto por linha + um rótulo por linha
python 00_preparar_dados.py linhas --textos <arquivo_textos> --rotulos <arquivo_rotulos> --saida dados/wos5736.csv
```

Ele mostra o número de documentos por classe, quantos textos repetidos há e o começo do
primeiro documento. Confiram: BBCNews tem 2.225 documentos em 5 classes; WOS-5736 tem
5.736 em 11 classes.

## 3. Features

```bash
python 01_extrair_features.py --base bbcnews --csv dados/bbcnews.csv
python 01_extrair_features.py --base wos5736 --csv dados/wos5736.csv
```

Usa a `encode_sbert` do `maretopic` sem alteração. Salva em `features/<base>/` os `.npy` de
cada encoder, os rótulos e um `registro.json` com tempos, `max_seq_length` e versões dos
pacotes.

## 4. Recuperação com as features originais

```bash
python 02_avaliar_recuperacao.py --base bbcnews
python 02_avaliar_recuperacao.py --base wos5736
```

Calcula P@2, P@4, P@16 e MAP@1000 em duas convenções (com e sem a própria consulta no topo
da lista) e compara com a Tabela 5. A coluna `maior_diferenca` mostra a maior distância
entre os nossos números e os da tabela. Resultado salvo em `resultados/recuperacao_<base>.csv`.

Diferenças na terceira casa decimal são normais (versões de bibliotecas, hardware).
Diferenças maiores nas duas convenções indicam que os dados ou o texto de entrada não são
os mesmos que o Thiago usou.
