# Reprodução do GRaCE (capítulo 5): etapa 1

Objetivo desta etapa: reproduzir a linha **Original Features** da Tabela 5 da dissertação
(recuperação com os vetores SBERT, antes de qualquer GRaCE). Ela não depende do top_K, do
número de líderes nem da questão do próprio documento nas listas do GRaCE. Se os números
baterem, os dados, os encoders e a avaliação estão iguais aos do Thiago, e só então vale
passar ao GRaCE.

Todos os comandos abaixo são rodados **a partir da raiz do repositório** (os scripts estão
em `scripts/`, e as pastas `dados/`, `features/` e `resultados/` são criadas na raiz).

## 1. Ambiente

Os pacotes do Thiago exigem Python 3.10 ou mais novo.

```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate      # no Windows: .venv-gpu\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install maretopic==1.0.0 interpretable-embeddings==2.0.0 pandas
```

O torch vem primeiro, de um índice para CUDA 12.6, porque o do PyPI é compilado para CUDA 13
e exige driver NVIDIA 580 ou mais novo; com um driver mais antigo (como o 535 da fiji) ele
cai para a CPU sem avisar, só com um UserWarning. Para conferir:
`python -c "import torch; print(torch.cuda.is_available())"` deve imprimir `True`.
Na fiji, o mContriever no BBC leva cerca de 30 s na GPU e 8 min na CPU, com os mesmos
vetores (diferença de até 3e-6). Sem GPU, basta pular a primeira linha do `pip`.

Na primeira execução os três encoders são baixados do HuggingFace.

## 2. Dados

Os scripts leem um CSV com as colunas `id, texto, rotulo`. O `00_preparar_dados.py` gera
esse CSV a partir de dois formatos:

```bash
# uma pasta por classe, um .txt por documento (BBCNews original)
python scripts/00_preparar_dados.py pastas --pasta raw/bbc --saida dados/bbcnews.csv
```

```bash
# um texto por linha + um rótulo por linha (WOS-5736 do servidor da UFMG)
python scripts/00_preparar_dados.py linhas --textos raw/wos5736/texts.txt --rotulos raw/wos5736/score.txt --saida dados/wos5736.csv
```

Ele mostra o número de documentos por classe, quantos textos repetidos há e o começo do
primeiro documento. Confiram: BBCNews tem 2.225 documentos em 5 classes; WOS-5736 tem
5.736 em 11 classes.

## 3. Features

```bash
python scripts/01_extrair_features.py --base bbcnews --csv dados/bbcnews.csv
```

```bash
python scripts/01_extrair_features.py --base wos5736 --csv dados/wos5736.csv
```

Usa a `encode_sbert` do `maretopic` sem alteração. Salva em `features/<base>/` os `.npy` de
cada encoder, os rótulos e um `registro.json`. Para cada encoder, o registro guarda o
tempo, o `max_seq_length`, um hash (SHA-256) dos textos e as versões dos pacotes **no
momento em que os vetores foram gerados**.

Se um `.npy` já existir, ele é reaproveitado só se o hash guardado for o mesmo dos textos
do CSV atual. Se não for, ou se não houver registro, o script para e pede para apagar o
`.npy`. Assim, uma mudança na preparação dos dados não reaproveita vetores antigos sem
avisar.

## 4. Recuperação com as features originais

```bash
python scripts/02_avaliar_recuperacao.py --base bbcnews
```

```bash
python scripts/02_avaliar_recuperacao.py --base wos5736
```

Calcula P@2, P@4, P@16 e MAP@1000 em duas convenções (com e sem a própria consulta no topo
da lista) e duas distâncias, e compara com a Tabela 5:

- **cosseno:** a da `build_ranked_lists` do Thiago, hipótese principal;
- **euclidiana**, sobre os vetores sem normalizar: diagnóstico, porque a seção 2.3.1 da
  dissertação fala em distância euclidiana. Só muda algo no mContriever, que não normaliza a
  saída. No MiniLM e no DistilRoBERTa as duas distâncias devem dar os mesmos números; o
  script imprime a norma dos vetores de cada encoder para conferir isso.

Antes de avaliar, o script confere no `registro.json` que todos os `.npy` vieram dos mesmos
textos que o `rotulos.npy`.

A coluna `maior_diferenca` mostra a maior distância entre os nossos números e os da tabela. Resultado salvo em `resultados/recuperacao_<base>.csv`.

Diferenças na terceira casa decimal são normais (versões de bibliotecas, hardware).
Diferenças maiores em todas as combinações de convenção e distância indicam que os dados ou o texto de entrada não são
os mesmos que o Thiago usou.
