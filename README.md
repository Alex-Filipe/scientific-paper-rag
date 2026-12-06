# Scientific Paper RAG

RAG para consultar artigos científicos com respostas e citações rastreáveis (documento e
página), construído com **LangChain** e orquestrado por um grafo **LangGraph** corretivo, com uma
tela de chat em **Streamlit** sobre a API. O modo extrativo roda localmente sem Docker, serviço
externo ou chave de API; a síntese com LLM é opcional.

![Tela Streamlit: pergunta sobre o artigo do ResNet, passos do grafo, resposta com citação e fonte com página](docs/assets/demo.gif)

*Pergunta em português sobre o artigo do ResNet (CVPR 2016), com `qwen2.5:1.5b-instruct` no
Ollama, Docling e reranker, gravada em tempo real num MacBook M4: os passos do grafo, a resposta
citando `[1]` e a fonte com página, seção e o número grifado.*

![Arquitetura: ingestão (loader, text splitter, embeddings, Chroma), memória da conversa (checkpointer SQLite) e o grafo LangGraph da pergunta (contextualize, retrieve, rerank, grade, rewrite ou abstain, generate, validate ou fallback, remember)](docs/assets/architecture.svg)

Os nós tracejados são opcionais; por padrão o fluxo é linear: `retrieve -> generate`, mais o
`validate` quando há LLM. Numa conversa, o checkpointer do LangGraph guarda o estado do grafo por
conversa: `contextualize` reescreve a pergunta de continuação com o histórico antes da busca, e
`remember` anexa a pergunta e a resposta ao histórico.

| Etapa | Tecnologia |
|---|---|
| Leitura de PDF | `pypdf` (padrão) ou **Docling** (opcional: layout, seções e tabelas) |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`, tamanho em palavras) |
| Vetores | Chroma local via `langchain-chroma` |
| Busca | Híbrida: BM25+ e vetores fundidos por Reciprocal Rank Fusion |
| Reordenação | Cross-encoder multilíngue pré-treinado (FastEmbed, ONNX), opcional |
| Geração | `ChatOllama` (local) ou `ChatOpenAI` (Responses API), com citações validadas |
| Orquestração | LangGraph: busca, geração e validação das citações e dos números; avaliação dos trechos e reescrita da pergunta opcionais |
| Conversas | Checkpointer do LangGraph (`SqliteSaver`, uma thread por conversa) com reescrita das perguntas de continuação |
| Entrada | CLI (Typer), API FastAPI com streaming SSE e tela Streamlit |

Detalhes e decisões em [`docs/architecture.md`](docs/architecture.md).

## Como executar

Requer Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

```bash
paper-rag ingest data/artigos/
paper-rag ask "Qual é a principal contribuição do artigo?" --show-steps
paper-rag evaluate evaluation/retrieval_baseline.json
paper-rag serve
```

O índice fica salvo (`.data/chroma`), então cada artigo é ingerido uma vez só. `paper-rag ingest`
aceita um arquivo ou uma pasta. Com uma pasta, sincroniza o índice com ela (inclusive subpastas):
indexa os arquivos novos ou alterados, pula os que não mudaram (pelo hash do conteúdo e das
configurações de leitura, sem converter o PDF de novo) e tira do índice os documentos dessa pasta
cujo arquivo foi apagado. Documentos enviados por upload ou ingeridos arquivo a arquivo nunca são
removidos.

**Pasta de artigos:** `paper-rag serve` faz o mesmo sozinho com a pasta de `RAG_PAPERS_DIR`
(padrão `data/artigos/`, fora do git e criada se não existir) ao subir. Basta pôr os PDFs nela e
subir a API; com a API rodando, o botão de sincronizar da tela (ou `POST /documents/sync`) lê os
que chegaram depois. `RAG_PAPERS_DIR=` (vazio) desliga a pasta, e a tela passa a oferecer upload.

API interativa: `http://127.0.0.1:8000/docs`.

| Endpoint | Função |
|---|---|
| `GET /documents` | Lista os documentos indexados: título, origem, nº de trechos e de páginas |
| `GET /config` | Configuração do serviço (só leitura): backend e modelo, avaliador, embeddings, leitura de PDF, reranker, `top_k` e chaves padrão |
| `POST /documents` | Ingere texto (`title`, `text`, `source`) |
| `POST /documents/upload` | Ingere um arquivo `.pdf`, `.txt` ou `.md`; reenviar o mesmo nome substitui a versão anterior |
| `POST /documents/sync` | Sincroniza agora a pasta de `RAG_PAPERS_DIR` (a API também sincroniza ao subir), como `paper-rag ingest <pasta>`, e devolve o que foi adicionado, atualizado, mantido, removido ou falhou |
| `POST /questions` | Resposta estruturada: texto, status, citações (página, seção, trecho inteiro em `text`, início em `excerpt` e, com o reranker, `search_rank` e `rerank_score`) e passos do grafo |
| `POST /questions/stream` | Mesmo fluxo via Server-Sent Events: `step`, `token` e `answer` (o `answer` final prevalece sobre os tokens) |
| `GET /conversations` | Conversas mais recentes primeiro (`limit`, padrão 20) e o total: id, título (1ª pergunta), nº de perguntas e hora da última |
| `GET /conversations/{id}` | Abre uma conversa: cada pergunta com a resposta completa (como em `POST /questions`) e o rascunho do modelo |
| `DELETE /conversations/{id}` | Apaga a conversa |

As duas rotas de pergunta aceitam, além de `question` e `top_k`, as chaves opcionais
`grade_documents` e `validate_numbers`, que valem só para aquela pergunta e substituem
`RAG_GRADE_DOCUMENTS` e `RAG_VALIDATE_NUMBERS`, e `conversation_id`: a pergunta entra nessa
conversa (criada no primeiro uso; o id é escolhido pelo cliente, como um UUID), é lida à luz das
anteriores e fica guardada. Sem `conversation_id`, a pergunta é respondida sozinha e nada é
guardado (CLI e avaliação continuam assim).

**Conversas:** guardadas pelo checkpointer do LangGraph em `.data/conversations.sqlite`
(`RAG_CONVERSATIONS_DB`; vazio desliga), por isso sobrevivem a reiniciar a API. Fica só o último
checkpoint de cada conversa, que já tem o histórico inteiro, e nenhuma é apagada sozinha. Uma
pergunta de continuação ("e o top-1?") é reescrita com as 3 últimas trocas antes da busca
(`RAG_CONTEXTUALIZE`, padrão ligado; sem LLM a pergunta passa como foi escrita). Medição em
[`docs/architecture.md`](docs/architecture.md#memória-da-conversa).

## Tela (Streamlit)

Chat sobre a API. A barra lateral tem, no topo, o título e "Nova conversa" e, logo abaixo, as
conversas guardadas: as 20 mais recentes, com "Ver mais" para as anteriores; um clique abre a
conversa e a lixeira ao lado a apaga. O "?" do título "Conversas" explica onde elas ficam, o limite
da lista e a memória; o passo "Contexto da conversa" mostra como a pergunta de continuação foi
reescrita. Embaixo, uma linha
com a contagem dos artigos indexados ("34 artigos indexados"), e não a lista, que não caberia com
centenas de artigos. Com a pasta de artigos (padrão), um botão pequeno ao lado da contagem
sincroniza a pasta na hora; sem ela (`RAG_PAPERS_DIR=`), aparece "Adicionar artigo" (upload). Dois
blocos recolhidos guardam o resto: "Ajustes da resposta" ("Mostrar fontes", trechos por resposta,
"avaliar trechos" e "validar números") e "Sobre o sistema" (modelo, busca, reordenação, leitura de
PDF, memória, pasta e endereço da API). Os passos do grafo aparecem enquanto a resposta é gerada, e cada
resposta traz o selo do status (`respondida`, `fallback`, `não verificada`, `abstenção`,
`extrativa`) e as citações `[n]`. A chave "Mostrar fontes" (desligada por padrão) mostra de onde
veio cada resposta: o trecho inteiro com página, com as citadas abertas e os números da resposta
grifados. Quando a validação descarta ou não confere a resposta, os trechos aparecem sempre.
Quando o modelo esquece as citações, a resposta aparece marcada como não verificada em vez de ser
trocada pelas evidências. A tela só conversa com a API, então suba as duas em terminais separados:

```bash
python -m pip install -e ".[ui]"
RAG_GENERATION_BACKEND=ollama paper-rag serve
```

```bash
paper-rag ui
```

A tela abre em `http://localhost:8501`. `--api-url` aponta para outra API e `--headless` não abre o
navegador. As chaves da tela valem por pergunta; o modelo e o avaliador (`RAG_GRADER_MODEL`) são
escolhidos ao subir a API. Detalhes em
[`docs/architecture.md`](docs/architecture.md#tela-streamlit).

## Leitura de PDF com Docling (opcional)

O padrão lê a camada de texto de cada página com `pypdf`: é leve e rápido, mas deixa marcas da
diagramação (`T able`, `W e`, nomes de glifos, números dos eixos das figuras). O
[Docling](https://github.com/docling-project/docling) usa modelos de layout e de tabela e devolve
o texto limpo, com a seção de cada trecho:

```bash
python -m pip install -e ".[docling]"
RAG_PDF_PARSER=docling paper-rag ingest data/artigo.pdf
RAG_PDF_PARSER=docling RAG_GENERATION_BACKEND=ollama paper-rag serve
```

- As citações e a tela mostram a seção (`p. 6 · 4.1. ImageNet Classification`), e a página
  continua exata: o trecho nunca cruza páginas.
- As tabelas viram uma linha por linha (`ResNet-152 19.38 4.49`), o formato que o `validate` usa.
- A bibliografia fica fora do índice e não ocupa vagas do top-k; `RAG_INDEX_REFERENCES=true` a
  mantém. Com `pypdf` não há seções, então ela continua indexada.
- Custo: o extra instala o PyTorch (cerca de 2 GB no ambiente), a primeira conversão baixa cerca
  de 500 MB de modelos do Hugging Face e um artigo de 9 páginas leva ~10 s, contra 0,2 s do
  `pypdf`. Não usa OCR: serve para PDFs com texto, como os de artigos.

No artigo do ResNet, a busca ficou empatada com o `pypdf`. Na geração com o
`qwen2.5:1.5b-instruct`, das 23 respostas (de 52) que mudaram, 15 melhoraram e 7 pioraram, e o
prompt ficou 17% menor. A comparação completa está em
[`docs/architecture.md`](docs/architecture.md#leitura-de-pdf-docling).

## Reranker (opcional)

A busca híbrida traz 20 candidatos e um cross-encoder pré-treinado lê cada par (pergunta, trecho)
para escolher os `top_k` que vão para o modelo. Ele roda em ONNX na CPU pelo FastEmbed, sem
PyTorch, e o modelo padrão, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (471 MB, Apache 2.0), é
multilíngue, então funciona com perguntas em português sobre artigos em inglês:

```bash
python -m pip install -e ".[rerank]"
RAG_RERANK=true paper-rag ask "Qual é a taxa de aprendizado inicial no ImageNet?" --show-steps
RAG_RERANK=true RAG_GENERATION_BACKEND=ollama paper-rag serve
```

- O reranker vira o passo `rerank` do grafo, que na tela aparece como "Reordenação" e diz de que
  posição da busca veio cada trecho. `RAG_RERANK_MODEL` troca o modelo.
- O modelo baixa na primeira pergunta para `.data/models`; cada pergunta leva cerca de 1 s a mais
  num MacBook M4.

No artigo do ResNet (26 perguntas, sem LLM), o trecho que responde à pergunta passou a aparecer no
top-4 em 78 de 84 casos, contra 69 só com a busca (dois parsers × dois embeddings), e em primeiro
lugar em 54, contra 36. Um modelo maior (`jina-reranker-v2`) acertou 2 a mais, mas leva o dobro do
tempo e proíbe uso comercial. A comparação está em
[`docs/architecture.md`](docs/architecture.md#reranker-cross-encoder).

Na geração com o `qwen2.5:1.5b-instruct`, a resposta passou a citar o trecho certo em 57 de 84
casos, contra 45. Das 79 respostas (de 104) que mudaram, 23 melhoraram e 14 pioraram (já com a
checagem de eco do `validate`); boa parte das perdas é o modelo pequeno lendo a coluna errada da
tabela mesmo com o trecho certo.

## Embeddings semânticos

Instale a opção `semantic` (o modelo é baixado na primeira execução para `.data/models`) e use o
mesmo backend ao ingerir e consultar:

```bash
python -m pip install -e ".[semantic]"
RAG_EMBEDDING_BACKEND=semantic paper-rag ingest data/artigo.pdf
RAG_EMBEDDING_BACKEND=semantic paper-rag ask "Qual é a contribuição?"
paper-rag evaluate evaluation/retrieval_paraphrases.json --embedding semantic --retrieval-mode both
```

Com o Ollama rodando, o backend `ollama` usa o **`bge-m3`** (1,2 GB), o melhor medido com 17
artigos, sobretudo nas perguntas de continuação:

```bash
ollama pull bge-m3
RAG_EMBEDDING_BACKEND=ollama paper-rag ingest data/artigos
```

Hashing é o backend padrão e serve de referência. `RAG_EMBEDDING_MODEL` vazio usa o modelo
padrão de cada backend (MiniLM no `semantic`, `bge-m3` no `ollama`). `--embedding both` compara
hashing e semantic, e `--retrieval-mode both` compara busca vetorial e híbrida. Cada backend tem
sua própria coleção no Chroma (`.data/chroma`).

A busca lê cada trecho precedido do artigo (título e nome do arquivo) e da seção
(`RAG_CHUNK_HEADER`, ligado por padrão); o texto mostrado nas fontes e enviado ao LLM não muda.
Com 17 artigos, isso levou o trecho certo ao top-4 em 18 de 21 perguntas de atribuição, contra 9
sem o cabeçalho; com o `bge-m3`, a 19 (ver
[Busca com 17 artigos](docs/architecture.md#busca-com-17-artigos)).

## Síntese com LLM (opcional)

O padrão `extractive` lista as evidências sem chamar um serviço externo. Para usar um modelo local,
instale o [Ollama](https://ollama.com), inicie o serviço e baixe um modelo pequeno:

```bash
ollama pull qwen2.5:1.5b-instruct
RAG_GENERATION_BACKEND=ollama RAG_OLLAMA_MODEL=qwen2.5:1.5b-instruct \
  paper-rag ask "Qual é a principal contribuição do artigo?" --show-steps
```

Se o serviço não iniciar pelo aplicativo, rode `ollama serve` em outro terminal.

Para usar a API da OpenAI, instale a opção `openai` e configure a chave no ambiente; o uso da API
pode gerar custos:

```bash
python -m pip install -e ".[openai]"
export OPENAI_API_KEY="sua-chave"
RAG_GENERATION_BACKEND=openai RAG_OPENAI_MODEL=gpt-6-astra \
  paper-rag ask "Qual é a principal contribuição do artigo?"
```

As respostas devem citar os trechos como `[1]`, `[2]` etc. O nó `validate` confere as citações e
os números. Se uma citação não existir, ou se um número da resposta não estiver na pergunta nem
nos trechos citados, o sistema mostra as evidências em vez da síntese. A exceção é quando o
número está na linha certa de outro trecho recuperado: aí a citação é corrigida para esse trecho
(`RAG_VALIDATE_NUMBERS=false` desliga a checagem de números). Uma resposta que repete as
instruções do prompt, o que o modelo de 1,5B às vezes faz, também é trocada pelas evidências.

Por padrão o fluxo é linear (busca → geração, uma chamada ao LLM). Os nós corretivos são
opcionais: `RAG_GRADE_DOCUMENTS=true` avalia cada trecho recuperado e `RAG_MAX_REWRITES=1`
reescreve a pergunta quando nenhum trecho ajuda. `RAG_GRADER_MODEL` permite usar nesses nós um
modelo maior que o gerador. Com o `qwen2.5:1.5b-instruct`, a avaliação mostrou que o avaliador não
distingue o trecho certo dos demais e troca respostas certas por abstenções. Com o
`qwen2.5:7b-instruct` só no `grade`, as respostas erradas ou inventadas caíram de 10 para 2 em 26
perguntas, ao custo de ~15 s por pergunta; veja a
[avaliação da geração](docs/architecture.md#avaliação-da-geração).

```bash
ollama pull qwen2.5:7b-instruct
RAG_GENERATION_BACKEND=ollama RAG_GRADE_DOCUMENTS=true RAG_GRADER_MODEL=qwen2.5:7b-instruct \
  paper-rag ask "Qual é o erro top-5 do ResNet-152?" --show-steps
```

## Qualidade

```bash
ruff check .
mypy src
pytest
```

O CI bloqueia regressões tanto na busca vetorial quanto na híbrida, usando perguntas diretas e
parafraseadas. A versão anterior, implementada sem frameworks, está na tag `v0.1.0-manual`.

A avaliação da **geração** chama o LLM, por isso fica fora do CI. Ela compara o fluxo linear com
o grafo corretivo em 124 perguntas sobre 17 artigos de temas próximos (ResNet, VGG, GoogLeNet,
Inception-v3, AlexNet, DenseNet, EfficientNet, Transformer, BERT, RoBERTa, ALBERT, ViT, DeiT, Swin
Transformer, MViT, Faster R-CNN e Mask R-CNN): diretas, vagas, de tabela, em português, sem
resposta e de **atribuição**, que pedem um valor (weight decay, batch, erro no ImageNet) que outros
artigos também informam. Cada citação esperada diz de qual artigo é. Os PDFs não são versionados:
baixe os links de `evaluation/generation_papers.json` (conferidos por sha256) numa pasta e
informe-a:

```bash
RAG_GENERATION_BACKEND=ollama RAG_PDF_PARSER=docling RAG_RERANK=true \
  paper-rag evaluate-generation --papers-dir <pasta> --config linear --runs 1
paper-rag evaluate-generation --report .data/evaluation/generation-papers-<data>.jsonl
```

O relatório traz acertos, parciais, erradas com citação válida, abstenções corretas e falsas,
`fallback`, falsos negativos do `grade`, chamadas ao LLM, tokens e latência por pergunta, além de
uma comparação pareada com o fluxo linear. Os vereditos são lexicais (fatos esperados na
resposta); confira as respostas no JSONL gerado. Com o `qwen2.5:1.5b-instruct` e 17 artigos, o
fluxo linear acerta 58 de 112 respondíveis com a busca antiga e 59 com `bge-m3` e cabeçalho
(revisão manual): a busca nova leva o trecho certo ao top-4 em 93 casos (eram 76), mas o modelo
pequeno não aproveita, e a atribuição fica em 6 a 7 de 21, por abstenção falsa ou número de outro
trecho. O gargalo passou a ser o gerador. Detalhes em
[Busca com 17 artigos](docs/architecture.md#busca-com-17-artigos).

As perguntas de **continuação** ("e o top-1?") têm uma avaliação da busca própria, também fora
do CI: 69 casos sobre os mesmos 17 artigos (53 continuações e 16 trocas de assunto), cada um
com a conversa anterior. O comando busca cada pergunta de quatro formas (como foi digitada, colada à
anterior, reescrita pelo nó `contextualize` e reescrita à mão) e conta em quantos casos o
trecho-gabarito ficou no top-k:

```bash
RAG_GENERATION_BACKEND=ollama RAG_PDF_PARSER=docling RAG_RERANK=true \
  paper-rag evaluate-followups --papers-dir <pasta>
```

Com um artigo só, a reescrita do `qwen2.5:1.5b-instruct` empatava com a pergunta como foi
digitada. Com sete, o assunto deixa de estar implícito e ela acha o trecho em 18 de 37
continuações, contra 12 da pergunta digitada e 22 da versão escrita à mão; perde 1 de 12 trocas de
assunto. Por isso a memória fica ligada. Os resultados estão em
[Memória da conversa](docs/architecture.md#memória-da-conversa). Os números de sete artigos são da
etapa 8; com 17, só a busca foi medida, sem a reescrita (ver
[Busca com 17 artigos](docs/architecture.md#busca-com-17-artigos)).
