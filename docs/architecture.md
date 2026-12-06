# Arquitetura

## Visão geral

Monólito modular em Python. O pipeline usa os pacotes mantidos do ecossistema LangChain
(`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-ollama`,
`langchain-openai`) e orquestra a pergunta com um grafo **LangGraph**.

```text
ingestão:  arquivo -> PaperLoader (pypdf | Docling) -> RecursiveCharacterTextSplitter -> embeddings -> Chroma
pergunta:  LangGraph (contextualize -> retrieve -> [rerank] -> grade -> [rewrite -> retrieve] -> generate -> validate | abstain -> remember)
conversa:  checkpointer SQLite do LangGraph: o estado do grafo, com o histórico, guardado por conversa (thread)
```

Por padrão `grade` e `rewrite` ficam desligados e o fluxo é linear (`retrieve -> generate`); a
[avaliação da geração](#avaliação-da-geração) explica por quê. O `rerank` (cross-encoder) é
opcional e só entra no grafo quando ligado ([Reranker](#reranker-cross-encoder)). `contextualize`
e `remember` só fazem algo numa conversa ([Memória da conversa](#memória-da-conversa)).

## Módulos

| Módulo | Responsabilidade |
|---|---|
| `documents.py` | `PaperLoader` (PDF por página com `pypdf` ou Docling, TXT/MD), limpeza de ligaduras/hifenização e chunking por palavras, com a seção de cada trecho, a bibliografia fora e o cabeçalho de busca (`chunk_header`, `search_text`) |
| `docling_parser.py` | Leitura com Docling (extra `docling`): itens em ordem de leitura → uma página por documento, com os inícios de seção, tabelas linha a linha e itens cortados na troca de página |
| `embeddings.py` | `HashingEmbeddings` (baseline sem download), `FastEmbedEmbeddings` (semântico, CPU) e `OllamaEmbeddings` (backend `ollama`, ex.: `bge-m3`) |
| `vectorstore.py` | `ChunkIndex`: coleção Chroma persistente por espaço de embeddings; guarda e embute o trecho com o cabeçalho e devolve o texto limpo (`VectorRetriever`) |
| `retrieval.py` | `BM25Retriever`, `RRFRetriever` e `HybridSearch` (BM25 + vetores via RRF) |
| `rerank.py` | `CrossEncoderReranker`: reordena os candidatos da busca com um cross-encoder do FastEmbed (ONNX, extra `rerank`) |
| `generation.py` | Prompts (inclusive o da reescrita com o histórico), fábrica de modelos de chat, validação de citações e modo extrativo |
| `numbers.py` | Leitura de números (`4,49`/`4.49`, `50k`) usada pelo `validate` e pela tela, sem LangChain |
| `graph.py` | Grafo LangGraph corretivo, com a reescrita da pergunta de continuação (`contextualize`) e o histórico (`remember`) |
| `conversations.py` | `ConversationStore`: o `SqliteSaver` do LangGraph aberto no primeiro uso, mais o que ele não oferece (listar, abrir, apagar e manter só o último checkpoint de cada conversa) |
| `service.py` | `RagService`: ingestão (arquivo, texto ou pasta espelhada com `sync_folder`), busca, `ask` e `stream` (numa conversa, pelo grafo com checkpointer), usado por CLI, API e avaliação |
| `models.py` | Resposta estruturada: texto, status, citações (com página) e passos do grafo; conversas (perguntas com as respostas e resumo para a lista) |
| `api.py` / `cli.py` | Portas de entrada; a API expõe streaming por Server-Sent Events e sincroniza a pasta de artigos ao subir (`lifespan`) |
| `ui/` | Tela Streamlit: `client.py` (cliente `httpx` e parser do SSE), `view.py` (lógica de apresentação sem Streamlit) e `app.py` (a tela) |
| `evaluation/` | Busca: datasets, Recall@K, MRR e gates do CI. Geração: dataset com artigo real, vereditos, auditoria do `grade` e relatório (só CLI). Continuações: busca da pergunta de continuação de quatro formas (`followups.py`, só CLI) |

## Grafo LangGraph

```text
START -> contextualize -> retrieve -> [rerank] -> grade --(há trechos úteis)--> generate --(resposta do LLM)--> validate -> remember -> END
                                                    |                                \--(extrativo ou abstenção)--> remember
                                                    |--(nenhum útil e ainda pode reescrever)--> rewrite -> retrieve
                                                    \--(nenhum útil)--> abstain -> remember
```

- **contextualize:** numa conversa com perguntas anteriores, o LLM (o de `RAG_GRADER_MODEL`, se
  houver) reescreve a pergunta de continuação como pergunta completa, a partir das 3 últimas
  trocas, e ela vira a pergunta da busca e da geração. Sem histórico (primeira pergunta ou fora de
  uma conversa), passa direto, sem passo nem chamada ao LLM. Sem LLM, com
  `RAG_CONTEXTUALIZE=false` ou com uma resposta que não serve como pergunta, a pergunta segue como
  foi escrita, e o passo diz por quê.
- **retrieve:** busca híbrida com `RAG_CANDIDATE_K` candidatos por ranker e corte final em `top_k`.
  Com o reranker ligado, devolve os `RAG_CANDIDATE_K` primeiros da fusão, sem cortar.
- **rerank:** só existe com `RAG_RERANK=true`. Um cross-encoder dá uma nota a cada par (pergunta
  original, trecho) e mantém os `top_k` de nota mais alta. O passo diz de que posições da busca
  vieram os trechos que ficaram; cada citação guarda `search_rank` e `rerank_score`.
- **grade:** o LLM julga cada trecho separadamente (`sim`/`não`, uma chamada por trecho). Resposta
  ilegível mantém o trecho. Opcional: `RAG_GRADE_DOCUMENTS=true` (padrão `false`; sem LLM é sempre
  pulado), ou `grade_documents` numa pergunta da API.
- **rewrite:** o LLM reescreve a pergunta como consulta técnica. Limitado por `RAG_MAX_REWRITES`
  (padrão `0`). `grade` e `rewrite` podem usar outro modelo com `RAG_GRADER_MODEL`.
  Se a consulta reescrita não tiver palavras (por exemplo, só um número), a pergunta original é
  mantida.
- **generate:** sem LLM, lista as evidências (`extractive`). Com LLM, gera um rascunho; se o
  modelo se abstiver, termina aí.
- **validate:** recusa o rascunho que repete as instruções do prompt (8 palavras seguidas, sem
  contar a frase de abstenção), que o 1,5B às vezes devolve com o `[1]` do exemplo. Depois, aceita
  o rascunho só se as citações `[n]` existirem e se todo número da resposta
  aparecer na pergunta ou nos trechos citados (`RAG_VALIDATE_NUMBERS`, padrão `true`). A
  comparação aceita formatos diferentes (`4,49`/`4.49`, `50.000`/`50k`, `1,7 milhão`/`1.7M`) e
  ignora as referências do artigo (`[10, 41]`). Se a resposta cita um único trecho e os números
  estão em outro trecho recuperado, numa linha que também tem uma palavra da pergunta (como em
  `34 layers 28.54 25.03`), a citação é corrigida para esse trecho. Nos demais casos, mostra as
  evidências (`fallback`). `validate_numbers` numa pergunta da API substitui `RAG_VALIDATE_NUMBERS`.
- **abstain:** responde que não há evidência suficiente.
- **remember:** acrescenta ao histórico (`messages`) a pergunta como foi digitada, com a versão
  reescrita junto, e a resposta completa, para a tela redesenhar a conversa ao abri-la de novo.
  Não registra passo. Fora de uma conversa, o estado é descartado no fim e nada fica guardado.

Cada nó registra um `Step`. Em `POST /questions/stream` os passos chegam como eventos `step`, os
tokens da geração como `token` e a resposta final como `answer`. Os tokens saem antes da validação
das citações: o cliente deve substituir o texto parcial pelo do evento `answer`, que pode ser
`fallback` (evidências) ou `abstained`.

## Decisões

1. **Chroma local** guarda vetores e textos sem servidor nem Docker. Cada espaço de embeddings tem
   sua própria coleção, evitando comparar vetores incompatíveis; trocar de backend exige reingerir.
2. **Reingestão sem órfãos nem duplicatas:** antes de adicionar um documento, todos os chunks dele
   são removidos. O documento é identificado por título + origem: na CLI, o caminho absoluto; no
   upload da API, o nome do arquivo (reenviar o mesmo nome substitui a versão anterior). O mesmo
   artigo ingerido pela CLI e pela API vira dois documentos.
3. **Busca híbrida por padrão:** BM25+ (sem acentos e sem stop words, só chunks com termos em
   comum) e busca vetorial fundidos por Reciprocal Rank Fusion. Cada ranker contribui
   `RAG_CANDIDATE_K` candidatos antes do corte, para que a fusão tenha o que reordenar.
4. **Sem `langchain-community` e sem `langchain-classic`:** o `langchain-community` foi
   descontinuado em 2026 e o `langchain-classic` é legado. Loader, BM25, RRF e FastEmbed são
   implementações pequenas sobre as interfaces de `langchain-core` (`BaseLoader`,
   `BaseRetriever`, `Embeddings`), como o próprio LangChain recomenda para componentes simples.
5. **BM25 em memória:** o índice lexical é reconstruído a partir do Chroma em cada busca. É
   suficiente para dezenas de artigos; para corpus grande, trocar por um índice persistente.
6. **Geração segura:** os prompts tratam as evidências como dado não confiável, exigem citações e
   definem uma frase exata de abstenção. O modo extrativo continua sendo o padrão.
7. **Avaliação no CI:** Recall@K e MRR bloqueiam regressões na busca vetorial e híbrida, com
   perguntas diretas e parafraseadas.
8. **Avaliação trecho a trecho:** com o `qwen2.5:1.5b`, pedir a lista dos trechos úteis gerava
   números inexistentes (`3, 5, 6, 7, 8` para 4 trechos), e artigos têm suas próprias referências
   entre colchetes (`[40]`). Um `sim`/`não` por trecho é o formato que o modelo pequeno segue.
9. **Fluxo linear por padrão:** com o `qwen2.5:1.5b-instruct`, o `grade` manteve 27% dos
   trechos-gabarito e 27% dos demais, ou seja, não filtrou relevância; só se absteve mais. O
   `rewrite` não trouxe ganho e somou 2,5 a 3,4 chamadas por pergunta. Com o
   `qwen2.5:7b-instruct` só no `grade` (`RAG_GRADER_MODEL`), os erros caem de 10 para 2 em 26
   perguntas, mas cada pergunta leva ~15 s; fica como opção, não como padrão.
10. **Avaliação da geração fora do CI:** depende do Ollama e leva cerca de 4 s por pergunta. Os
    testes cobrem o avaliador com um LLM falso.
11. **Validação como nó próprio:** a validação saiu de dentro do `generate` e virou o nó
    `validate`, com uma checagem a mais: números sem suporte nos trechos citados, e a correção da
    citação quando o número está na linha certa de outro trecho. São regras lexicais, sem LLM.
    Com o reranker apareceu um terceiro caso, o modelo devolvendo as próprias instruções com o
    `[1]` do exemplo; o `validate` também o recusa.
12. **Docling opcional, `pypdf` como padrão:** o Docling limpa o texto e dá as seções, mas
    instala o PyTorch, baixa modelos e leva ~10 s por artigo; na busca empatou com o `pypdf`. O CI
    não instala o extra: a lógica de páginas e seções é testada com itens falsos do Docling, e a
    conversão real é um teste opcional (`PAPER_RAG_DOCLING_TESTS=1`).
13. **Bibliografia fora do índice (com seções):** as referências não respondem perguntas sobre o
    conteúdo e tiravam vagas do top-k. Só o Docling sabe onde ela começa; `RAG_INDEX_REFERENCES`
    a mantém.
14. **Reranker opcional, como nó próprio:** o cross-encoder pré-treinado melhora a busca em todas
    as combinações de parser e embedding, mas baixa um modelo de 471 MB e soma cerca de 1 s por
    pergunta. Fica desligado por padrão, como o embedding semântico e o Docling, e vira o nó
    `rerank` quando ligado, para aparecer como passo na tela. Um LLM como reranker e um modelo
    treinado por nós foram descartados (ver [Reranker](#reranker-cross-encoder)).
15. **Conversas no checkpointer do LangGraph:** o histórico é o próprio estado do grafo, guardado
    por conversa num SQLite, e não uma tabela nossa. A pergunta de continuação é reescrita antes
    da busca, ligada por padrão com LLM (ver [Memória da conversa](#memória-da-conversa)).
16. **Cabeçalho de busca em cada trecho, ligado por padrão:** a busca (embedding, BM25 e
    reranker) lê o trecho precedido do artigo (título e, quando difere, o nome do arquivo) e da
    seção; o texto mostrado e o enviado ao LLM não mudam. Com 17 artigos, sem ele a busca não
    sabia de qual artigo era cada trecho; com ele, a atribuição na busca dobrou. Não custa tempo
    nem dependência (ver [Busca com 17 artigos](#busca-com-17-artigos)). `RAG_CHUNK_HEADER=false`
    desliga; mudar reindexa a pasta.
17. **`bge-m3` opcional, hashing como padrão:** o embedding pelo Ollama (`RAG_EMBEDDING_BACKEND=ollama`)
    é o melhor medido na busca, sobretudo nas continuações, mas baixa 1,2 GB e precisa do Ollama
    ao indexar e ao buscar. Fica opcional, como o Docling e o reranker; testes e CI seguem com
    hashing.

## Teste com artigo real

ResNet (He et al., CVPR 2016, 9 páginas em duas colunas), `qwen2.5:1.5b-instruct` no Ollama,
`top_k=4`, 7 perguntas (diretas, vaga, sem resposta, numérica e duas em português):

- **Extração (`pypdf`):** a ordem das colunas sai correta e as tabelas viram linhas legíveis
  (`ResNet-152 19.38 4.49`). Ligaduras (`ﬁ`) e hifenização de fim de linha agora são limpas. Ainda
  ficam espaços espúrios (`W e`, `T able`, `CIF AR-10`), números dos eixos das figuras e expoentes
  perdidos (`1.8×109`); o parser opcional com Docling resolve os dois primeiros
  ([Leitura de PDF](#leitura-de-pdf-docling)).
- **Páginas citadas:** corretas (conferidas com `pdftotext`), porque os chunks nunca cruzam páginas.
- **Latência:** 2,5 a 5,1 s por pergunta na CLI (média 4,0 s, MacBook M4), incluindo até 9
  chamadas ao LLM quando há reescrita.
- **Grafo:** o avaliador de 1,5B quase não discrimina. Com o prompt "ajuda a responder", descarta
  trechos bons (falsas abstenções, sobretudo com pergunta em português e artigo em inglês). Com
  um prompt tolerante, aprova tudo e o fluxo vira linear. A reescrita costuma produzir uma
  resposta inventada em vez de uma consulta. A [avaliação da geração](#avaliação-da-geração)
  mediu isso com dataset.
- **Geração:** a validação garante citações existentes, não respostas fiéis. O modelo errou
  perguntas diretas ("vanishing gradients" em vez de degradação) citando trechos válidos.

## Avaliação da geração

Pergunta: o grafo corretivo dá respostas melhores que o fluxo linear com o mesmo modelo?

**Método.** `paper-rag evaluate-generation` com `evaluation/generation_resnet.json`: 26 perguntas
sobre o ResNet (6 diretas, 4 vagas, 5 de tabela, 6 em português, 5 sem resposta no artigo); desde a
etapa 8 esse arquivo deu lugar a `evaluation/generation_papers.json`, com sete artigos (ver
[Com vários artigos](#com-vários-artigos)). Cada
pergunta traz a resposta de referência, os fatos esperados (com variantes como `4,49`/`4.49`) e
citações literais com página. Um trecho é **gabarito** quando contém uma dessas citações. O
avaliador registra, por pergunta, o veredito (correta, parcial, errada, abstenção, `fallback`),
se a resposta citou um trecho-gabarito, o que o `grade` manteve ou descartou, as chamadas ao LLM
por nó, os tokens e a latência. Configurações: linear (`RAG_GRADE_DOCUMENTS=false`,
`RAG_MAX_REWRITES=0`), só grade e grade + rewrite; `top_k=4`; `qwen2.5:1.5b-instruct`; MacBook M4.

**Cache do Ollama.** O Ollama 0.34 guarda em cache vários prompts: um prompt de 1.600 tokens
repetido cai de 2 s para 0,05 s. Como as configurações compartilham prompts, a latência dependia
da ordem das rodadas. O avaliador descarrega e recarrega o modelo antes de cada pergunta (cerca de
0,7 s, fora do tempo medido). Com o cache limpo, 3 rodadas deram respostas idênticas; com o cache
ativo, 2 de 156 respostas mudaram. A variação entre rodadas vista no teste anterior vinha do cache,
não da amostragem.

**Resultados** (vereditos revisados à mão; o juiz lexical concordou em 48 de 64 respostas
distintas, sendo generoso nas vagas e rígido em traduções). As tabelas de configurações foram
medidas antes do nó `validate`; o efeito dele está no fim da seção.

| | linear | grade | grade + rewrite |
|---|---|---|---|
| **hashing** | | | |
| Corretas / parciais (de 21) | 8 / 6 | 6 / 2 | 6 / 2 |
| Erradas com citação válida | 6 | 4 | 5 |
| Abstenções falsas | 0 | 9 | 8 |
| `fallback` | 1 | 0 | 0 |
| Sem resposta: abstém / inventa (de 5) | 1 / 4 | 4 / 1 | 4 / 1 |
| Chamadas ao LLM por pergunta | 1,0 | 4,5 | 7,0 |
| Latência média | 3,3 s | 4,1 s | 5,2 s |
| **semantic** | | | |
| Corretas / parciais (de 21) | 9 / 4 | 4 / 2 | 5 / 2 |
| Erradas com citação válida | 7 | 2 | 3 |
| Abstenções falsas | 0 | 13 | 11 |
| `fallback` | 1 | 0 | 0 |
| Sem resposta: abstém / inventa (de 5) | 1 / 4 | 4 / 1 | 4 / 1 |
| Chamadas ao LLM por pergunta | 1,0 | 4,3 | 7,7 |
| Latência média | 4,1 s | 4,4 s | 5,8 s |

- **O `grade` não filtra relevância com o 1,5B:** manteve 27% dos trechos-gabarito e 27% dos
  demais trechos das perguntas respondíveis (26% e 26% com semantic). Nas perguntas sem resposta
  manteve 5 a 10%, por isso se abstém mais. O efeito é trocar respostas erradas por abstenções
  falsas, e zerou as perguntas de tabela.
- **O `rewrite` não trouxe ganho:** os mesmos acertos do grade (um a mais com semantic, um erro a
  mais com hashing) por 2,5 a 3,4 chamadas a mais por pergunta.
- **O gargalo é o gerador:** o trecho-gabarito está no top-4 em 17 de 21 perguntas nos dois
  backends, mas o modelo acerta 8 ou 9. Ele pega a linha errada da tabela, cita referências do
  artigo como se fossem fatos e responde mal em português (1 de 6).
- **Respostas longas:** o pico de 13,5 s não veio do `grade`. O gerador divagou até o limite de
  512 tokens numa pergunta vaga.

**Avaliador maior.** Num teste só do avaliador (os 4 trechos da primeira busca de cada pergunta,
hashing), o prompt não salvou o 1,5B: com o prompt atual ele mantém 27% dos trechos-gabarito e
27% dos demais; com um prompt tolerante ("palavras-chave ou significado relacionado"), 95% e 85%,
o que equivale ao fluxo linear. O `qwen2.5:7b-instruct` separa de fato: mantém 64% dos
trechos-gabarito, 16% dos demais e nenhum trecho das perguntas sem resposta, a 2,7 s por trecho.
O prompt tolerante não melhorou o 7B. A rodada completa com o 7B só no `grade`
(`RAG_GRADER_MODEL`, gerador 1,5B, hashing, uma rodada):

| | linear | grade (1,5B) | grade (7B) |
|---|---|---|---|
| Corretas / parciais (de 21) | 8 / 6 | 6 / 2 | 9 / 3 |
| Erradas com citação válida | 6 | 4 | 2 |
| Abstenções falsas | 0 | 9 | 6 |
| `fallback` | 1 | 0 | 1 |
| Sem resposta: abstém / inventa (de 5) | 1 / 4 | 4 / 1 | 5 / 0 |
| Corretas + abstenções corretas (de 26) | 9 | 10 | 14 |
| Latência média | 3,3 s | 4,1 s | 14,7 s |

Com o 7B como avaliador, as respostas erradas ou inventadas caem de 10 para 2 e todas as perguntas
sem resposta viram abstenção. Em troca, ele ainda descarta 36% dos trechos-gabarito, sobretudo de
tabela e das perguntas em português (6 abstenções falsas), e a latência fica 4,5 vezes maior.
Um acerto a mais ou a menos não é significativo com 21 perguntas; a queda dos erros é.

Decisão: fluxo linear por padrão, porque roda com o modelo pequeno e responde em ~3 s. Quem
prefere não receber respostas inventadas pode usar `RAG_GRADE_DOCUMENTS=true` com
`RAG_GRADER_MODEL=qwen2.5:7b-instruct` (~15 s por pergunta e um modelo de 4,7 GB). O `rewrite`
fica desligado nos dois casos. O prompt do avaliador foi escolhido com as mesmas perguntas do
teste, então os números do 7B são um pouco otimistas.

**Validação de números.** Com o fluxo linear (cache limpo, uma rodada, mesmos rascunhos do
gerador), corretas / erradas + inventadas, em 21 respondíveis e 5 sem resposta:

| | sem validação | só checagem | checagem + correção da citação |
|---|---|---|---|
| hashing | 8 / 10 | 6 / 8 | 8 / 9 |
| semantic | 9 / 11 | 6 / 7 | 8 / 9 |

Só a checagem trocou 11 de 52 respostas por evidências: 6 erradas ou inventadas e 5 corretas. Em
4 dessas corretas o número estava certo, mas citado no trecho errado (o 28,54% citado como [1]
quando estava em [2]); a quinta tinha um detalhe inventado. A correção da citação recupera essas
4, agora citando o trecho certo, e readmite 3 erradas cujo número aparece numa linha com uma
palavra da pergunta (o 73,8% da tabela do VOC, o 3,57% e um "Fig. 7"). Uma regra mais simples,
que corrige a citação para qualquer trecho com o número, recuperou 5 e readmitiu 4, e no hashing
voltou exatamente ao resultado sem validação. Somando os dois backends, o padrão (checagem +
correção) fica com 1 correta a menos e 3 erradas a menos que sem validação, e as respostas
corretas passam a citar o trecho certo. A regra foi escolhida olhando estes mesmos 11 casos, então
o ganho é otimista. A checagem não pega números copiados da linha errada do trecho citado (o
5,71% da Tabela 3 no lugar do 4,49%), nem respostas sem números.

### Com vários artigos

Com um artigo só, o assunto de toda pergunta está implícito: "qual o weight decay?" só tem uma
resposta. O dataset `evaluation/generation_papers.json` (etapa 8, 2026-12-06) junta sete artigos de
temas próximos: ResNet, VGG, GoogLeNet, Transformer, BERT, Swin Transformer e MViT. Erro no
ImageNet, weight decay, batch size e camadas aparecem em vários deles, com valores diferentes.

- **70 perguntas:** as 25 do ResNet, mais 41 respondíveis e 4 sem resposta sobre os outros seis.
  Oito perguntas do ResNet que ficaram ambíguas passaram a citar o artigo ("…to train the ResNet
  models on ImageNet?"), e a sem resposta sobre BLEU saiu, porque o Transformer responde (28,4).
- **Categoria `attribution`** (8 perguntas): um valor que outros artigos também informam, com a
  pergunta dizendo de qual artigo é (weight decay do VGG, do BERT e do Swin; taxa de aprendizado
  do VGG e do GoogLeNet; batch do BERT; erro de uma rede só do VGG; label smoothing do Transformer).
  As sem resposta novas também pedem atribuição: "o BLEU do BERT", "o VGG no Kinetics-400".
- **Citação com documento:** cada evidência diz de qual PDF é (`source`), e o trecho só conta como
  gabarito se tiver o mesmo texto, a mesma página e o mesmo documento. Com mais de um documento no
  dataset, uma evidência sem `source` é recusada ao carregar. Os PDFs ficam fora do git; o dataset
  traz o link e o sha256 de cada um. Todas as citações e todos os fatos foram conferidos no texto
  que o Docling indexa.

**Resultado** (fluxo linear, `qwen2.5:1.5b-instruct`, Docling, hashing, reranker, top-4, cache do
Ollama limpo, uma rodada; `.data/evaluation/generation-papers-linear.jsonl`). Revisei as 70
respostas e mudei 4 vereditos do juiz lexical: duas corretas viraram parciais (a "ideia
principal" respondida com um número da tabela; a taxa de 0,01 do aquecimento do CIFAR como se
fosse do ImageNet), uma errada virou parcial ("atalhos sem parâmetros", sem dizer identidade) e
uma errada virou correta ("MViT does not rely on ImageNet pre-training").

| | ResNet | Artigos novos | Total |
|---|---|---|---|
| Corretas / parciais | 12 / 3 de 21 | 22 / 0 de 41 | 34 / 3 de 62 |
| Erradas com citação válida | 6 | 10 | 16 |
| `fallback` / abstenção falsa | 0 / 0 | 7 / 2 | 7 / 2 |
| Sem resposta: abstém ou `fallback` / inventa | 1 / 3 de 4 | 3 / 1 de 4 | 4 / 4 de 8 |
| Trecho-gabarito no top-4 | 18 de 21 | 30 de 41 | 48 de 62 |
| Citou um trecho-gabarito | 14 | 14 | 28 |

Latência média de 3,4 s (máximo 4,9 s), uma chamada ao LLM por pergunta.

- **ResNet:** pelo juiz lexical, os mesmos 14 acertos de um artigo só (etapa 5, Docling, hashing e
  reranker). A busca perdeu dois trechos-gabarito para os outros artigos (20 → 18 no top-4).
- **Atribuição é o ponto fraco:** 2 corretas de 8. O gerador pega o número de outro contexto do
  mesmo artigo (o weight decay 0,01 do pré-treino do Swin no ImageNet-22K, a taxa de 10⁻³ do VGG
  com S = 384) ou de outro artigo: respondeu o BLEU do BERT com o 28,4 do Transformer, deu ao
  GoogLeNet o 7,9% que está na tabela do VGG e comparou o ResNet aos Vision Transformers com o
  texto do MViT.
- **`fallback`:** os 7 são de artigos novos, e em 5 deles o trecho-gabarito estava no top-4.
  Não investiguei se o `validate` recusou números certos.
- **Ressalvas:** uma rodada; perguntas escritas e vereditos revisados por mim (Claude), não pelo
  Alex; só o embedding hashing; sem comparar com `grade`.

### Busca com 17 artigos

Na etapa 8b (2026-12-06) o corpus da avaliação foi de 7 para **17 artigos**, com mais dez de temas
próximos aos atuais: AlexNet, Inception-v3, DenseNet, EfficientNet, ViT, DeiT, Faster R-CNN, Mask
R-CNN, RoBERTa e ALBERT (PDFs do arXiv em versão fixa, ou do NeurIPS no caso do AlexNet, com
link e sha256 nos datasets). Weight decay, batch, taxa de aprendizado, acurácia no ImageNet e
GLUE agora aparecem em três a seis artigos cada. Os casos da etapa 8 ficaram como estavam:

- `generation_papers.json`: 70 → **124 perguntas** (112 respondíveis e 12 sem resposta), sendo
  **21 de atribuição** (eram 8): o weight decay do AlexNet, do DenseNet, do Mask R-CNN e do ViT;
  o batch do AlexNet e do RoBERTa; a taxa do EfficientNet, do Faster R-CNN e do Inception-v3; o
  GLUE do ALBERT; o mask AP do Mask R-CNN; o top-1 do DeiT; o tempo de treino do AlexNet. As sem
  resposta novas também pedem atribuição ("o weight decay do ALBERT", que o artigo não informa).
- `followups_papers.json`: 49 → **69 casos** (53 continuações, das quais 10 com "E no X?", e 16
  trocas de assunto).

**Só a busca** (trecho-gabarito no top-4; Docling, busca híbrida, reranker mmarco, top-4, uma
rodada; script avulso que lê o Docling uma vez e indexa cada variante). Nas continuações, a
pergunta como foi digitada, colada à anterior e reescrita à mão:

| Variante | Geração (112) | Atribuição (21) | Continuações (53) | Trocas (16) |
|---|---|---|---|---|
| hashing, sem cabeçalho (configuração anterior) | 75 | 9 | 7 / 21 / 27 | 9 |
| hashing + título | 80 | 13 | 8 / 24 / 27 | 9 |
| hashing + título + seção | 83 | 13 | 8 / 23 / 26 | 9 |
| hashing + nome do arquivo + seção | 90 | 18 | 7 / 26 / 29 | 10 |
| hashing + só a seção | 79 | 11 | 7 / 20 / 26 | 9 |
| MiniLM (`semantic`) + arquivo + seção | 94 | 18 | 14 / 29 / 36 | 11 |
| `multilingual-e5-large` + arquivo + seção | 95 | 19 | 16 / 32 / 38 | 12 |
| `bge-m3` + arquivo + seção | 96 | 20 | 18 / 30 / 40 | 12 |
| `bge-m3`, sem cabeçalho | 81 | 13 | 15 / 21 / 35 | 11 |
| **`bge-m3` + título + arquivo + seção** (formato implementado) | **93** | **19** | **18 / 30 / 40** | 11 |
| idem, trechos de 350 palavras | 93 | 19 | 18 / 31 / 38 | 11 |
| idem, trechos de 500 palavras | 87 | 13 | 19 / 32 / 35 | 13 |

- **Os dez artigos novos derrubaram a busca dos casos antigos:** nas 37 continuações da etapa 8,
  a pergunta digitada caiu de 12 para 7 acertos, a colada de 20 para 14, e a escrita à mão de 22
  para 18.
- **O cabeçalho é o maior ganho, e o nome do artigo é o que pesa:** só a seção quase não ajuda,
  o título ajuda pouco e o nome do arquivo ajuda muito, porque as perguntas chamam o artigo pelo
  nome curto ("ResNet", "BERT") e o título real muitas vezes não o traz ("Deep Residual Learning
  for Image Recognition", "Attention Is All You Need"). Ressalva: os nossos PDFs têm o nome curto
  no arquivo; com arquivos de nome qualquer o ganho deve ficar mais perto da linha do título.
- **Embeddings:** `bge-m3` e `e5-large` empatam (1 a 2 casos é ruído) e ganham do hashing
  sobretudo nas continuações (à mão 29 → 38–40). O `bge-m3` indexa em 93 s, contra 286 s do e5
  (que no FastEmbed só existe na versão large, 2,24 GB, e pede os prefixos `query:`/`passage:`,
  postos por nós). O MiniLM fica perto (94), mas perde 4 continuações.
- **Trechos maiores não ajudaram:** 350 palavras empata; 500 piora (o mmarco lê só 512 tokens,
  cerca de 380 palavras, e o trecho maior dilui o número procurado). Os trechos seguem com 220.

**Geração com a busca nova** (fluxo linear, `qwen2.5:1.5b-instruct`, Docling, reranker, top-4,
cache do Ollama limpo, uma rodada; `.data/evaluation/generation-17-base.jsonl` e
`generation-17-bgem3-header.jsonl`). Revisei à mão as 26 respostas que mudaram de correta para
não correta ou o contrário, e mudei um veredito (a taxa do ResNet que mistura o aquecimento do
CIFAR passou de correta a parcial):

| | hashing, sem cabeçalho | `bge-m3` + cabeçalho |
|---|---|---|
| Trecho-gabarito no top-4 (112) | 76 | 93 |
| Corretas (112) | 58 | 59 |
| Atribuição correta (21) | 7 | 6 |
| Atribuição da etapa 8 correta (8) | 2 | 1 |
| Gabarito no top-4, mas resposta não correta | 23 | 38 |
| Sem resposta: abstém (12) | 4 | 3 |
| Latência média | 3,9 s | 4,5 s |

- **A busca deixou de ser o gargalo da atribuição; o gerador passou a ser.** O trecho certo chega
  ao top-4 em 19 de 21 perguntas de atribuição (eram 10), mas o 1,5B responde que não encontrou
  evidências em 6 delas (o weight decay do VGG e do AlexNet, o batch do AlexNet e do BERT) ou
  pega o número de outro trecho (o batch de 256 do BERT para o RoBERTa, a taxa de 10⁻³ do VGG com
  S = 384).
- As respostas que mudaram se compensam (13 melhoram, 12 pioram): é ruído de uma rodada.
- **Próximo passo natural:** o `qwen2.5:7b-instruct` como gerador (etapa 7), agora com a busca
  entregando o trecho certo; e mostrar o cabeçalho também no prompt, onde hoje o trecho vai só
  com o título do documento.
- **Ressalvas:** perguntas escritas por mim (Claude) olhando os trechos; uma rodada; vereditos
  revisados por mim; os nomes dos arquivos foram escolhidos por nós.

## Tela (Streamlit)

`paper-rag ui` roda `streamlit run src/paper_rag/ui/app.py` com o endereço da API em
`PAPER_RAG_API_URL` (padrão `http://127.0.0.1:8000`). A tela não importa o serviço: tudo passa
pela API, como faria um front-end separado.

```text
barra lateral: nova conversa, GET /conversations (lista), GET /conversations/{id} (abrir),
               DELETE /conversations/{id}, GET /config, GET /documents (contagem),
               POST /documents/sync (com pasta) ou POST /documents/upload (sem pasta) | recolhidos:
               ajustes da resposta (mostrar fontes, top-k, grade, validate), sobre o sistema
chat:          POST /questions/stream (com conversation_id) -> step (st.status) -> token
               (st.write_stream) -> answer
```

- **Barra lateral enxuta:** no topo, o título (`st.title`) e "Nova conversa", logo abaixo as
  conversas guardadas; embaixo, uma linha
  com a contagem dos artigos indexados, e não a lista: com 100 ou mais artigos, a lista empurrava
  todo o resto para baixo. A contagem é de tudo o que está no índice (o que o chat usa), e não só
  da pasta, porque o índice pode ter uploads ou cópias sincronizadas de outra pasta; por isso o
  texto diz "34 artigos indexados" e não "na pasta". Com a pasta de artigos, um botão pequeno
  (ícone, `type="tertiary"`) ao lado da contagem sincroniza na hora; sem pasta, "Adicionar artigo"
  (o upload, num `st.popover`) aparece abaixo, porque seria a única forma de pôr um artigo. Os
  dois não aparecem juntos: com a pasta, ela é o caminho. "Mostrar fontes", trechos por resposta
  (top-k) e as chaves "avaliar trechos" e "validar números" ficam em "Ajustes da resposta", e
  modelo, busca, reordenação, leitura de PDF, pasta e endereço da API em "Sobre o sistema", ambos
  recolhidos. A contagem é desenhada depois da ação (num `st.empty` reservado na linha), para já
  contar o resultado de uma sincronização ou upload na mesma execução.
- **Conversas:** a primeira pergunta depois de "Nova conversa" cria o id (`uuid4().hex`) e vai
  com `conversation_id`; as seguintes usam o mesmo id. A lista mostra as 20 mais recentes, uma
  por linha: o título (a 1ª pergunta, cortada em 28 caracteres, inteira na dica com o nº de
  perguntas e a hora da última) abre a conversa, e a lixeira ao lado a apaga. "Ver mais (N)"
  traz mais 20. Nada é apagado sozinho. A explicação para o usuário fica no "?" do título
  "Conversas": onde elas ficam (na API, sobrevivem a reiniciar), o limite da lista, como apagar e
  se a memória está ligada. A tela vazia diz que dá para continuar a pergunta anterior, e "Sobre
  o sistema" tem a linha "Memória". Abrir e apagar são callbacks dos botões (`on_click`), que
  rodam antes do script, então o histórico desenhado em seguida já é o da conversa aberta.
  Título e lixeira ficam em `st.columns([6, 1])`: num container horizontal, o título esticado
  empurrava a lixeira para a linha de baixo. Como a lista é desenhada antes da pergunta, a
  primeira pergunta de uma conversa nova termina com `st.rerun()` para listá-la.
- **Pasta de artigos (espelho):** `RagService.sync_folder`, usado por `paper-rag ingest <pasta>`,
  pela API ao subir e por `POST /documents/sync` (pasta de `RAG_PAPERS_DIR`), lê os `.pdf`, `.txt`
  e `.md` da pasta e subpastas (sem os ocultos). A origem de cada documento é o caminho relativo à pasta, igual ao
  nome de um upload do mesmo arquivo, que é substituído em vez de duplicado; uma cópia ingerida
  antes pelo caminho absoluto (`paper-rag ingest arquivo.pdf`) também sai. Cada trecho guarda a
  pasta (`folder`) e uma impressão digital (`fingerprint`: sha256 do arquivo, parser, tamanho e
  sobreposição dos trechos e se a bibliografia entra), e um arquivo com a mesma impressão é
  pulado, sem converter o PDF de novo. Documentos dessa pasta cujo arquivo sumiu saem do índice;
  uploads e documentos de outras pastas nunca. Um arquivo ilegível vai para `failed` e não para os
  outros (a CLI sai com código 1). A sincronização roda dentro da requisição: com Docling, cada
  artigo novo leva ~10 s, e o cliente da tela espera sem limite de leitura.
- **Pasta automática:** `RAG_PAPERS_DIR` tem padrão `data/artigos` (fora do git); vazio desliga a
  pasta. Ao subir, a API cria a pasta se ela não existir e a sincroniza (`api.sync_papers_folder`,
  no `lifespan` do FastAPI, numa thread), então basta pôr os PDFs nela e subir a API; o resumo vai
  para o log do uvicorn ("Papers folder data/artigos: 0 added, …, 1 unchanged …"). A sincronização
  fica no `lifespan`, e não em `create_app`, porque o módulo cria `app = create_app()` na
  importação e os testes montam várias APIs: só um servidor de verdade (ou `with TestClient(...)`)
  sincroniza. Arquivos sem mudança são pulados pela impressão digital, então subir de novo leva
  segundos, mas cada PDF novo é lido antes de a API aceitar requisições (~10 s com Docling), e até
  lá a tela diz que não conseguiu falar com a API.

- **SSE por POST:** o `EventSource` do navegador só faz GET, então `client.py` lê o
  `text/event-stream` da resposta `httpx` linha a linha (`parse_sse`, regras do WHATWG: `event:`,
  `data:` em várias linhas, comentários, evento incompleto descartado) e entrega eventos tipados
  (`StepEvent`, `TokenEvent`, `AnswerEvent`, `ErrorEvent`).
- **Tokens antes da validação:** os tokens do `generate` aparecem enquanto chegam, mas o texto
  final vem do evento `answer`, que pode ter a citação corrigida ou ter virado `fallback`. A
  correção de citação aparece em destaque. No `fallback`, a tela separa os dois motivos do
  `validate`:
  - **Sem citação válida:** o rascunho ocupa o lugar da resposta, com o selo `não verificada` e um
    aviso de que nem as fontes nem os números foram conferidos. A lista de evidências que a API
    manda nesse caso repete as fontes. No teste real, o rascunho era uma tradução fiel do trecho
    [3] que só esqueceu o `[3]`, enquanto 3 das 4 evidências eram referências bibliográficas.
  - **Número sem suporte:** a tela mostra as evidências e guarda o rascunho, que tem um número
    inventado, num expander fechado com o motivo.

  A regra do `validate` não mudou; a resposta continua com status `fallback`.
- **Chaves por pergunta:** "avaliar trechos" e "validar números" vão no corpo da pergunta
  (`grade_documents`, `validate_numbers`) e entram no estado do grafo; o modelo e o avaliador
  (`RAG_GRADER_MODEL`) continuam fixos ao subir a API, e a tela só os mostra. Com o grade ligado e
  sem avaliador separado, a tela avisa que o 1,5B troca acertos por abstenções.
- **Fontes sob demanda:** numa resposta aceita (`respondida`), os trechos ficam ocultos por padrão e
  só aparecem as citações `[n]` e a linha "4 fontes ocultas", porque o trecho inteiro das citadas
  ocupava a tela a cada resposta. A chave "Mostrar fontes" (em "Ajustes da resposta", e a linha
  diz onde) os mostra em todas as respostas da conversa, inclusive as anteriores. É só exibição
  (chave `show_sources` na sessão, não vai para a API) e fica desativada sem LLM. Nos outros status (`fallback`, não verificada,
  extrativa), os trechos aparecem sempre: são a própria evidência ou o que a tela manda conferir
  (`view.sources_hidden`).
- **Fontes:** cada trecho recuperado vira um `st.expander` com título e página, aberto quando foi
  citado, com o **trecho inteiro** (campo `text` da citação; o `excerpt` tem só os 280 primeiros
  caracteres e muitas vezes não chega ao número citado), não o PDF. Numa resposta aceita, os
  números que ela acrescenta à pergunta, os mesmos que o `validate` procurou, aparecem grifados
  em todos os trechos (`numbers.claimed_readings`, com as mesmas leituras `4,49`/`4.49`).
  Abaixo de cada trecho vem a posição na busca e a nota RRF; com o reranker, a posição depois de
  reordenar, a posição na busca e a nota do cross-encoder ("posição 2 após reordenar (4ª na
  busca) · nota 4,26"). Com o reranker, a barra lateral mostra o modelo e o passo "Reordenação"
  entra na caixa dos passos.
- **Compatibilidade:** o cliente ignora campos que não conhece e transforma payloads inesperados
  em `ApiError`, para que uma API mais nova não derrube a tela com um traceback.
- **Recarga de módulos:** quando um arquivo muda, o Streamlit descarrega os módulos da pasta da
  tela (`paper_rag.ui.*`), mas não os outros módulos do pacote. Um `ApiClient` guardado na sessão
  passaria a emitir eventos das classes antigas, e os `isinstance` das novas descartariam tudo (a
  resposta sumia em silêncio). Por isso a sessão guarda só o `httpx.Client` e o `ApiClient` é
  recriado a cada execução. Os turnos da conversa são recriados com a classe `Turn` atual
  (`view.revive`), e o status é comparado por valor, não por identidade. Mudanças fora de `ui/`
  (por exemplo, em `models.py`) só valem depois de reiniciar a tela.
- **Testes sem rede nem LLM:** o cliente roda contra o `TestClient` da própria API (que é um
  `httpx.Client`) e contra `httpx.MockTransport`; a tela roda pelo `AppTest` do Streamlit, com o
  modelo falso dos testes do grafo. O coverage mede `src/paper_rag` por pasta, porque o Streamlit
  executa o script como módulo `app`, fora do pacote.

**Teste real** (2026-11-22, `qwen2.5:1.5b-instruct`, hashing, índice novo): upload do PDF do
ResNet pela tela (42 trechos, 9 páginas, como na CLI); perguntas com o passo a passo aparecendo
durante a execução e os tokens chegando antes do selo; uma pergunta com "avaliar trechos" ligado
(3 de 4 trechos mantidos) e uma sem resposta no artigo (BLEU no WMT14), em que o modelo se absteve
com palavras próprias e citou `[1-3]`, e o `validate` a trocou por `fallback`. Na pergunta sobre o
erro top-1 da plain-34, a resposta citava 28,54% em `[1]` e o `excerpt` mostrava só a Tabela 1 do
começo do trecho; com o trecho inteiro, a linha `34 layers 28.54 25.03` da Tabela 2 aparece com o
número grifado. Na pergunta sobre o top-5 do ResNet-152 com modelo único, o 5,71% grifado em três
linhas mostra que a resposta veio da Tabela 3 (10-crop), não da linha de modelo único.

## Leitura de PDF (Docling)

`RAG_PDF_PARSER=docling` (extra `docling`, Docling 2.151) lê o PDF com o modelo de layout e o
TableFormer, sem OCR. `docling_parser.py` percorre os itens do `DoclingDocument` na ordem de
leitura:

- **Ignorados:** figuras (e o texto de dentro delas, como os números dos eixos), cabeçalhos e
  rodapés de página.
- **Mantidos:** parágrafos, títulos de seção, legendas, notas de rodapé, fórmulas (o texto do PDF,
  já que o reconhecimento de fórmulas fica desligado) e itens de lista com o marcador, para que a
  bibliografia continue `[16] S. Ioffe…`.
- **Tabelas:** uma linha por linha da tabela, com as células separadas por espaço e sem as
  repetições de células mescladas (`Maxout [9] 9.38`). É o formato que o `validate` usa para
  corrigir citações (`34 layers 28.54 25.03`).
- **Página exata:** o Docling junta num item só o parágrafo que continua na outra coluna ou na
  página seguinte. As partes são separadas na troca de página pelos `charspan` da proveniência.
  Esses deslocamentos ignoram o hífen de quebra de linha que o Docling remove, então o corte vai
  para o espaço mais próximo.
- **Hífens:** o Docling tira o hífen de toda palavra quebrada no fim da linha (`34layer`,
  `highlevel`). Um número colado numa palavra de 4 ou mais letras volta a ter hífen (`34-layer`);
  as palavras ficam como estão.
- **Seções:** cada página vira um documento com a lista de onde cada seção começa. O splitter
  corta a página como faz com o `pypdf`, e cada trecho recebe a seção que ocupa a maior parte dele.
  Um documento por seção foi testado e descartado: picava os trechos (alguns com 2 palavras) e o
  gabarito no top-10 com semantic caiu de 21 para 17.
- **Bibliografia:** a seção de referências (`References`, `Bibliography`, `Referências`) sai do
  texto antes do corte, salvo com `RAG_INDEX_REFERENCES=true`. Cada trecho guarda `page_count`,
  então o ResNet continua listado com 9 páginas, embora a 9 só tenha referências.

**Comparação no ResNet** (sem LLM, script avulso fora do repositório, MacBook M4). Os gates de
busca do CI usam textos sintéticos, não PDF, e não mudam.

| Texto | `pypdf` | Docling |
|---|---|---|
| Tempo de leitura | 0,2 s | 10 a 14 s (inclui carregar os modelos) |
| Palavras / trechos | 7.322 / 42 | 6.570 / 34 |
| Espaços espúrios (`T able`, `W e`, `Y . Bengio`, `CIF AR-10`) | 161 | 0 |
| Nomes de glifos (`rel/uni0075`) | 12 | 0 |
| Linhas só de números (eixos das figuras) | 9 | 0 |
| Expoentes perdidos (`1.8×109`) | 6 | 6 |
| Trechos de bibliografia | 6 | 0 |
| Citações do dataset de geração encontradas | 36 de 36 | 36 de 36 |

| Busca (21 perguntas com resposta) | `pypdf` | Docling |
|---|---|---|
| Gabarito no top-4, hashing / semantic | 17 / 17 | 17 / 18 |
| MRR no top-4, hashing / semantic | 0,58 / 0,64 | 0,56 / 0,58 |
| Gabarito no top-10, hashing / semantic | 19 / 21 | 19 / 20 |
| Vagas do top-4 com bibliografia (de 104), hashing / semantic | 7 / 1 | 0 / 0 |

Sem tirar a bibliografia, o Docling ficava com 16 / 18 no top-4. As diferenças são de 1 pergunta
em 21 e mudam de lado conforme o backend, então a busca empatou; o ganho está no texto que o
modelo e a tela recebem e nas seções.

**Geração** (`paper-rag evaluate-generation`, fluxo linear, `qwen2.5:1.5b-instruct`, cache do
Ollama limpo, uma rodada, 26 perguntas; `.data/evaluation/parser-*.jsonl`). Vereditos lexicais,
com revisão manual só das 23 respostas (de 52) que mudaram de um parser para o outro; três delas
foram corrigidas (por exemplo, "gatilhos" é uma resposta certa para "gates").

| | `pypdf` hashing | Docling hashing | `pypdf` semantic | Docling semantic |
|---|---|---|---|---|
| Corretas / parciais (de 21) | 11 / 0 | 13 / 0 | 8 / 1 | 12 / 2 |
| Erradas com citação válida | 8 | 6 | 8 | 7 |
| `fallback` | 2 | 2 | 4 | 0 |
| Sem resposta: abstém ou `fallback` / inventa (de 5) | 1 / 4 | 3 / 2 | 1 / 4 | 1 / 4 |
| Citou um trecho-gabarito | 12 | 12 | 9 | 12 |
| Tokens de entrada por pergunta | 1.724 | 1.441 | 1.790 | 1.458 |
| Latência média | 2,7 s | 3,0 s | 3,4 s | 3,2 s |

Nas 23 respostas que mudaram, 15 melhoraram com o Docling, 7 pioraram e 1 ficou igual. Os
ganhos vieram sobretudo de perguntas diretas e de tabela (o 27,2 de mAP do COCO e os 11,3 bilhões
de FLOPs passaram a sair certos) e de duas invenções nas perguntas sem resposta que viraram
abstenção ou `fallback`. As perdas foram respostas que estavam certas e passaram a pegar a linha
errada (`7.93%` no lugar de `28.54%`), uma resposta "não venceu nenhuma competição" e um BLEU
inventado. O prompt ficou 17% menor, porque o texto não carrega mais eixos, rodapés e
bibliografia. Com o cache limpo, a mesma entrada dá a mesma resposta (etapa 2), então as
diferenças vêm do texto e dos trechos, não de amostragem. Mesmo assim, pequenas mudanças no texto
fazem o modelo de 1,5B trocar respostas nos dois sentidos, e com 26 perguntas de um artigo só o
saldo de +8 é indicativo, não conclusivo. Os números absolutos não são comparáveis com os da
[avaliação da geração](#avaliação-da-geração), que teve todas as respostas revisadas à mão.

**Limitações que ficam:**

- Na página 1 do ResNet, o Docling põe a coluna da direita (Figura 1 e o fim da introdução) antes
  do Abstract. A página continua certa, mas um trecho mistura as duas colunas.
- Os expoentes continuam perdidos (`1.8×109`), e a Tabela 1 (arquitetura, com colchetes) continua
  ilegível com os dois parsers.
- Palavras com hífen quebradas no fim da linha perdem o hífen (`highlevel`).
- Rótulos de figura às vezes grudam em parágrafos vizinhos (`iter. (1e4)`).

## Reranker (cross-encoder)

A busca híbrida ordena os trechos fundindo duas listas (BM25 e vetores) sem nunca ler a pergunta
e o trecho juntos. Um cross-encoder lê os dois numa única passada do modelo e dá uma nota ao par.
Com `RAG_RERANK=true`, o `retrieve` passa os 20 primeiros candidatos da fusão
(`RAG_CANDIDATE_K`) e o nó `rerank` mantém os `top_k` de nota mais alta.

```bash
python -m pip install -e ".[rerank]"
RAG_RERANK=true paper-rag ask "Qual é o erro top-5 do ResNet-152?" --show-steps
```

- **FastEmbed, sem PyTorch:** o `TextCrossEncoder` do FastEmbed roda o modelo em ONNX na CPU; é a
  mesma biblioteca do embedding semântico. O modelo baixa na primeira pergunta para
  `RAG_MODEL_CACHE_DIR` (`.data/models`).
- **Modelo:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache 2.0), um MiniLM multilíngue
  treinado no mMARCO, a versão traduzida do MS MARCO em 14 idiomas, inclusive português. Ele não
  está na lista do FastEmbed e é registrado com `add_custom_model` na primeira carga.
  `RAG_RERANK_MODEL` troca o modelo (por exemplo, `jinaai/jina-reranker-v2-base-multilingual`).
- **Texto da nota:** o cross-encoder recebe a pergunta original, não a consulta reescrita, porque
  a resposta tem de atender à pergunta. Empates mantêm a ordem da busca.
- **Testes sem download:** os testes trocam o modelo por um cross-encoder falso (uma nota por
  palavra da pergunta encontrada no trecho); o CI não instala o extra nem baixa modelo.

**Escolha do modelo** (sem LLM, script avulso fora do repositório, MacBook M4): as 26 perguntas do
dataset de geração sobre o ResNet; um trecho é gabarito quando contém uma das citações esperadas.
Para cada pergunta, os mesmos 20 candidatos da busca híbrida foram reordenados por três modelos:
um pequeno só em inglês, o mmarco e o maior multilíngue que o FastEmbed oferece.

| Gabarito no top-4 (de 21) / MRR@4 | só a busca | MiniLM-L6 (inglês) | mmarco (multilíngue) | jina v2 (multilíngue) |
|---|---|---|---|---|
| `pypdf`, hashing | 17 / 0,58 | 18 / 0,69 | 19 / 0,74 | 20 / 0,80 |
| `pypdf`, semantic | 17 / 0,64 | 20 / 0,75 | 20 / 0,77 | 21 / 0,85 |
| Docling, hashing | 17 / 0,56 | 19 / 0,68 | 20 / 0,77 | 20 / 0,78 |
| Docling, semantic | 18 / 0,58 | 20 / 0,69 | 19 / 0,76 | 19 / 0,77 |
| **Soma no top-4 (de 84)** | 69 | 77 | 78 | 80 |
| Gabarito em 1º lugar (de 84) | 36 | 47 | 54 | 57 |
| Entrou / saiu do top-4 | | 12 / 4 | 13 / 4 | 14 / 3 |
| Tempo extra por pergunta (20 pares) | | 0,5 a 0,65 s | 0,9 a 1,2 s | 2,0 a 2,5 s |
| Download / licença | | 91 MB / Apache 2.0 | 471 MB / Apache 2.0 | 1,1 GB / CC-BY-NC-4.0 |

- **O ganho vem de ligar um reranker, qualquer um:** os três melhoram as quatro combinações. O
  gabarito no top-4 vai de 69 para 77 a 80 (o máximo possível era 83, porque numa pergunta o
  gabarito não está entre os 20 candidatos) e o MRR@4 médio, de 0,59 para 0,70 a 0,80. Entre os
  modelos, a diferença é de 1 a 3 perguntas em 84.
- **As perdas são quase todas em português:** "O que é a opção B de atalhos no artigo?" com
  Docling caiu da posição 2 ou 3 para 11 a 17, e o modelo só em inglês jogou a pergunta sobre a
  taxa de aprendizado da posição 1 para a 14. Nas 6 perguntas em português (24 casos), o
  gabarito no top-4 fica em 18 só com a busca, 17 com o MiniLM, 18 com o mmarco e 20 com o jina:
  o ganho vem das perguntas em inglês, e o mmarco só empata com a busca em português.
- **Por que o mmarco:** fica perto do jina (78 × 80 no top-4, 0,76 × 0,80 de MRR), custa metade
  do tempo e um terço do download, e tem licença Apache. O jina proíbe uso comercial
  (CC-BY-NC-4.0). O MiniLM em inglês é o mais rápido, mas é o que mais erra em português.
  `BAAI/bge-reranker-base`, também do FastEmbed, cobre só inglês e chinês e ficou de fora.
- **Nota mínima para se abster:** testei se a maior nota do reranker separa as perguntas sem
  resposta das demais. Não separa: em nenhum modelo um limiar exclui mais de 1 das 5 sem resposta
  sem excluir também perguntas com resposta. O reranker só reordena; abster continua com o `grade`.
- **Gates do CI com o reranker** (fora do CI, que não baixa modelo): baseline e paráfrases ficam
  em 1,000 / 1,000 (Recall@3 / MRR) com hashing e semantic; nas paráfrases com hashing, a busca
  sem reranker fica em 0,800 / 0,567.

**Geração** (`paper-rag evaluate-generation`, fluxo linear, `qwen2.5:1.5b-instruct`, cache do
Ollama limpo, uma rodada, 26 perguntas; `.data/evaluation/rerank-*.jsonl` comparado com os
`parser-*.jsonl` da etapa do Docling, que têm a mesma configuração sem reranker). Vereditos
lexicais, antes → depois:

| | `pypdf` hashing | `pypdf` semantic | Docling hashing | Docling semantic |
|---|---|---|---|---|
| Corretas / parciais (de 21) | 11 / 0 → 9 / 1 | 8 / 0 → 10 / 1 | 12 / 0 → 14 / 0 | 13 / 1 → 14 / 0 |
| Erradas com citação válida | 8 → 9 | 9 → 9 | 7 → 6 | 7 → 6 |
| `fallback` | 2 → 2 | 4 → 1 | 2 → 1 | 0 → 1 |
| Sem resposta: abstém ou `fallback` / inventa (de 5) | 1 / 4 → 1 / 4 | 1 / 4 → 1 / 4 | 3 / 2 → 1 / 4 | 1 / 4 → 1 / 4 |
| Gabarito no top-4 | 17 → 19 | 17 → 20 | 17 → 20 | 18 → 19 |
| Citou um trecho-gabarito | 12 → 13 | 9 → 14 | 12 → 15 | 12 → 15 |
| Latência média | 2,7 → 3,6 s | 3,4 → 4,3 s | 3,0 → 4,1 s | 3,2 → 4,6 s |

Como a ordem dos trechos no prompt muda, 79 das 104 respostas mudaram de texto. Revisei todas à
mão: **22 melhoraram, 15 pioraram e 42 ficaram equivalentes** (5 / 6, 6 / 3, 4 / 3 e 7 / 3 nas
quatro colunas, na mesma ordem); com a checagem de eco descrita abaixo, 23, 14 e 42. Os vereditos lexicais erram em alguns casos, nos dois sentidos:
"atalhos com gatilhos" é a resposta certa sobre as highway networks, e "Evidências [1]: Não
encontrei evidências…" é uma abstenção, embora tenha passado pelo `validate` como resposta.

- **Ganhos:** perguntas de tabela (o 27,2 de mAP do COCO nos dois embeddings com `pypdf`, os 11,3
  bilhões de FLOPs, o 6,43% com 1,7 milhão de parâmetros), o tamanho do CIFAR-10 e a taxa de
  aprendizado em português, perguntas sobre degradação que passaram a citar o erro de treino em
  vez de overfitting, e duas invenções a menos nas perguntas sem resposta (um BLEU e uma acurácia
  no MNIST).
- **Perdas:** o modelo agora recebe a Tabela 2 em primeiro lugar e lê a coluna errada da linha
  `34 layers 28.54 25.03` (25,03% em vez de 28,54%, em 3 das 4 colunas); o erro do ensemble virou
  7,40%; duas perguntas sem resposta que davam `fallback` passaram a inventar um número.
- **Repetição do prompt:** em 3 respostas com `pypdf` o modelo devolveu as próprias instruções
  ("Responda no idioma da pergunta…"), e o `validate` as aceitou, porque elas contêm `[1]`. Isso
  não tinha acontecido em nenhuma rodada anterior. O `validate` passou a recusar a resposta que
  repete 8 palavras seguidas das instruções. Nas 1.006 respostas gravadas até aqui, a regra pega
  só essas 3 (e nenhuma outra mesmo com 4 palavras). Aplicada às mesmas respostas, as 3 viram
  `fallback`: com `pypdf`, as erradas ficam em 8 (hashing) e 7 (semantic), e os `fallback`, em 3
  e 3. Uma variante continua passando: "Evidências [1]: Não encontrei evidências…" (2 vezes com
  Docling) é uma abstenção que o `validate` aceita como resposta.
- **Custo:** cerca de 1 s a mais por pergunta (de 0,8 a 1,4 s), ou 30 a 45%.

O reranker melhora o que o gerador recebe: o trecho-gabarito vai para o top-4 em 78 de 84 casos
(eram 69) e a resposta cita um trecho-gabarito em 57 (eram 45). A resposta melhora menos, com
saldo de +7 em 79 respostas que mudaram, porque o gerador de 1,5B continua errando a linha ou a
coluna da tabela mesmo com o trecho certo em `[1]`. Com 26 perguntas de um artigo só, o saldo é
indicativo, não conclusivo.

## Memória da conversa

Uma conversa é uma thread do checkpointer do LangGraph (`SqliteSaver`, pacote
`langgraph-checkpoint-sqlite`), num SQLite em `.data/conversations.sqlite`
(`RAG_CONVERSATIONS_DB`; vazio desliga, e a API responde 400 a quem mandar `conversation_id`).
O id da conversa é o `thread_id`, escolhido pelo cliente (`^[A-Za-z0-9_-]{1,64}$`; a tela usa um
UUID). A API tem `GET /conversations` (mais recentes primeiro, com o total), `GET
/conversations/{id}` e `DELETE /conversations/{id}`, e `POST /questions` e `/questions/stream`
aceitam `conversation_id`.

**Decisões:**

- **Checkpointer, não tabela própria:** o checkpointer já guarda o estado do grafo por thread,
  inclusive `messages` (com o redutor `add_messages`), então o histórico não precisa de tabela.
  O que ele não oferece (listar as threads e apagar os checkpoints antigos) são poucas consultas
  SQL nas tabelas dele (`checkpoints`, `writes`), em `ConversationStore`: o `BaseCheckpointSaver`
  não lista threads, e o `SqliteSaver.prune` não está implementado.
- **Dois grafos compilados:** `graph`, sem checkpointer, atende CLI, avaliação e perguntas sem
  `conversation_id`; o mesmo `builder` compilado com o checkpointer atende as conversas (e é
  recompilado só quando `graph` é trocado, como fazem os testes). Fora de uma conversa nada é
  gravado.
- **Estado zerado a cada pergunta:** o checkpointer devolve o estado inteiro da pergunta anterior,
  então a entrada de cada pergunta repõe todas as chaves da pergunta (trechos, rascunho, resposta,
  status, citações, reescritas, chaves `grade_documents`/`validate_numbers`). `steps` tem redutor
  (soma as listas) e é zerado com `Overwrite([])`; sem isso, os passos das perguntas anteriores
  apareciam de novo. Só `messages` acumula.
- **Um checkpoint por pergunta:** `durability="exit"` grava o estado só no fim da execução, e não
  depois de cada nó. Depois de cada pergunta, `keep_latest` apaga os checkpoints anteriores da
  conversa: o último já tem o histórico inteiro, e guardar todos faria o arquivo crescer com o
  quadrado do número de perguntas. Nada no projeto volta no tempo para um checkpoint antigo.
- **A resposta inteira no histórico:** a mensagem do assistente leva a resposta como a API a
  manda (status, citações com o trecho, passos) e o rascunho do modelo, em `additional_kwargs`.
  `GET /conversations/{id}` devolve cada pergunta como `POST /questions`, e a tela a redesenha com
  o mesmo código. A mensagem do usuário leva a pergunta digitada e a reescrita: o histórico que vai
  para o LLM usa a reescrita, para que uma cadeia ("e o top-1?", depois "e no CIFAR?") continue
  presa ao assunto mesmo quando a primeira pergunta sai da janela de 3 trocas.
- **Tipos do estado declarados:** o serializador do checkpointer avisa (e, em versões futuras,
  recusa) tipos do projeto que não conhece; `Step` e `AnswerStatus` entram na lista
  `allowed_msgpack_modules`.
- **Banco aberto no primeiro uso:** um comando que nunca toca numa conversa não cria o arquivo. A
  conexão usa `check_same_thread=False`, porque a API responde numa pool de threads; o lock do
  `SqliteSaver` serializa o acesso.

**Reescrita (`contextualize`):** o prompt tem uma regra (trocar "ele", "isso", "lá" pelo que
indicam, completar continuações curtas, repetir a pergunta que já se sustenta, manter o idioma,
não responder) e 5 exemplos em pares, em português e inglês, um deles de troca de assunto mantida
como está. As respostas do histórico vão sem os `[n]` e cortadas em 300 caracteres. A resposta do
modelo é aceita só como pergunta: primeira linha, sem rótulo nem aspas, até 300 caracteres, sem
citação `[n]` (seria uma resposta, não uma pergunta) e diferente das perguntas anteriores (o 1,5B
às vezes repetia a anterior). Na primeira versão do prompt, com menos exemplos e sem a regra dos
pronomes, o 1,5B devolvia quase sempre a pergunta sem mudança e, em alguns casos, a traduziu ou
repetiu a anterior.

**Medição com um artigo** (2026-12-02, `paper-rag evaluate-followups`, artigo do ResNet com Docling, hashing,
reranker e top-4): 23 casos em `evaluation/followups_resnet.json` (hoje dentro de
`evaluation/followups_papers.json`), cada um com a conversa
anterior. São 17 continuações (pronomes, como "Quais camadas formam o bloco dele?", e elipses,
como "E o weight decay?"; 3 em inglês) e 6 trocas de assunto, que já se sustentam e não podem ser
estragadas. Cada pergunta é buscada de quatro formas: como foi digitada; colada à pergunta
anterior, o que faria um sistema sem reescrita; reescrita pela mesma função do nó; e reescrita à
mão, o teto. Conta-se o trecho-gabarito no top-4 depois do reranker; o MRR foi calculado do JSONL.

| Consulta | Continuações (17) | Trocas de assunto (6) | MRR das continuações | Tempo da reescrita |
|---|---|---|---|---|
| Como foi digitada | 13 | 4 | 0,598 | — |
| Colada à anterior | 11 | 3 | 0,510 | — |
| Reescrita, `qwen2.5:1.5b-instruct`, 1º prompt | 12 | 4 | 0,549 | 0,31 s |
| Reescrita, `qwen2.5:1.5b-instruct` | 13 | 4 | 0,490 | 0,36 s |
| Reescrita, `qwen2.5:7b-instruct` | 13 | 4 | 0,505 | 1,63 s |
| Reescrita à mão | 16 | 4 | 0,627 | — |

- **Com um artigo só, o assunto já está implícito:** "E o weight decay?" acha o trecho sem dizer
  "ResNet". Por isso a pergunta como foi digitada vai bem, e colar a anterior piora: as palavras
  da outra pergunta puxam a busca para o trecho dela.
- **A reescrita do modelo empata com a pergunta crua:** o 1,5B mudou 11 das 23 perguntas;
  ganhou um caso ("Qual erro o ResNet de 110 camadas consegue nele?", que só acha o CIFAR-10 com o
  nome) e perdeu outro ("What about the ensemble on the test set?" virou uma pergunta com "ResNet-152"
  e "ImageNet", palavras que puxaram outros trechos). O 7B mudou 15, ganhou 2 e perdeu 2, e leva
  4,5 vezes mais. O MRR menor vem do mesmo efeito: palavras de contexto que diluem a busca.
- **A reescrita nunca estragou uma troca de assunto:** nas 6, com os dois modelos, o trecho ficou
  na mesma posição da pergunta crua. As 2 que ficam fora do top-4 falham também reescritas à mão.
  Colar a anterior acerta uma delas e perde outras duas.
- **O teto é maior:** a reescrita à mão acha 16 de 17. A distância para 13 é o que um modelo ou
  um prompt melhor poderia ganhar.

**Medição com sete artigos** (2026-12-06, etapa 8, mesma configuração;
`evaluation/followups_papers.json`, `.data/evaluation/followups-papers-1.5b.jsonl`). Os 23 casos
do ResNet continuam, com o artigo nomeado no histórico e na versão à mão quando ficaram ambíguos
("Qual mini-batch foi usado no treino do ResNet no ImageNet?"). Entraram 26 casos sobre os outros
seis artigos: 16 continuações em que o artigo só aparece no histórico ("E o weight decay?" depois
de uma pergunta sobre o Swin), 4 que mantêm o assunto e trocam de artigo ("E no BERT?", "What
about BERT?") e 6 trocas de assunto entre artigos. Trecho-gabarito no top-4 (MRR entre parênteses):

| Grupo | Casos | Digitada | Colada à anterior | Reescrita 1,5B | À mão |
|---|---|---|---|---|---|
| Continuações do ResNet | 17 | 7 (0,31) | 10 (0,40) | 9 (0,34) | 12 (0,46) |
| Continuações dos artigos novos | 16 | 5 (0,27) | 10 (0,45) | 7 (0,39) | 8 (0,45) |
| Outro artigo ("E no BERT?") | 4 | 0 | 0 | 2 (0,33) | 2 (0,33) |
| Trocas de assunto | 12 | 8 | 4 | 7 | 8 |
| **Total** | 49 | 20 | 24 | 25 | 30 |

A reescrita levou 0,34 s por pergunta.

- **Agora a reescrita ajuda:** nas 37 continuações ela acha o trecho em 18, contra 12 da pergunta
  digitada, e chega a 18 dos 22 da versão à mão. Nas 4 que trocam de artigo, a digitada ("E no
  BERT?") não acha nada; a reescrita acha 2, o mesmo que a versão à mão.
- **Colar a anterior acerta mais continuações (20), mas estraga as trocas de assunto** (4 de 12).
  A reescrita é a melhor no total (25 de 49).
- **Perdeu uma troca de assunto por traduzir:** "What convolution filter size do the VGG networks
  use?" virou "Qual tamanho de filtro de convolução usam os VGG networks?", apesar da regra de
  manter o idioma, e o trecho caiu do top-4.
- **Colar a anterior sem LLM quase empata:** nas continuações ela faz 20 e a reescrita 18; a
  reescrita só vence no total porque não estraga as trocas de assunto. Uma regra sem LLM (colar só
  quando a pergunta é curta ou tem pronome) não foi medida e pode empatar.
- **A busca virou o gargalo:** mesmo escrita à mão, a pergunta não acha o trecho em 15 de 37
  continuações; "Quantas camadas tem o GoogLeNet?" não traz o trecho que diz "22 layers deep".
  As continuações do ResNet caíram de 16 para 12 na versão à mão com os outros seis artigos no
  índice.

**Decisão: ligada por padrão com LLM** (`RAG_CONTEXTUALIZE=true`; sem LLM a pergunta passa como
foi escrita), confirmada pelo Alex em 2026-12-02 e de novo em 2026-12-06, depois da medição com
sete artigos. Com um artigo ela empatava; com sete, ganha 6 de 37 continuações da pergunta
digitada e perde 1 de 12 trocas de assunto, por cerca de 0,35 s por pergunta. O gerador também
recebe a pergunta reescrita, então "ele" não chega ao LLM sem referência.
`RAG_CONTEXTUALIZE=false` desliga.

**Teste real** (2026-12-02, `qwen2.5:1.5b-instruct`, Docling, reranker): na conversa sobre o
CIFAR-10, "E quantas classes ele tem?" foi reescrita como "Quantas classes tem o CIFAR-10 usado no
artigo?", e a resposta foi "O CIFAR-10 tem 10 classes. [1]", aceita pelo `validate`. Na conversa
sobre o top-5 do ResNet-152, "E o do ensemble no conjunto de teste?" ficou como estava (o 1,5B a
julgou completa), mas a busca achou o trecho e a resposta foi 3,57% com a citação corrigida. As
duas conversas continuaram na lista depois de reiniciar a API e a tela, abri-las redesenhou as
respostas, e a lixeira apagou uma delas (no banco, ficou 1 checkpoint para a outra).

**Limitações:**

- A medição tem 49 casos escritos por mim (Claude), uma rodada e só o embedding hashing.
- O 1,5B deixa muitas continuações como estão e às vezes traduz a pergunta; a reescrita usa só as
  3 últimas trocas.
- As conversas não têm dono: sem autenticação, quem acessa a API vê e apaga todas.
- Duas perguntas ao mesmo tempo na mesma conversa (duas abas) leem o mesmo checkpoint, e a
  última a gravar apaga a pergunta da outra.
- A lista abre o último checkpoint de cada conversa mostrada (20 por vez), com o histórico
  inteiro. Com dezenas de perguntas por conversa é rápido; milhares pediriam uma tabela de índice.
- A CLI não tem conversas: `paper-rag ask` continua respondendo uma pergunta sozinha.

## Comparação com a versão manual (`v0.1.0-manual`)

Mesmos datasets, `top_k=3`:

| Dataset | Configuração | Manual (Recall@3 / MRR) | LangChain (Recall@3 / MRR) |
|---|---|---|---|
| baseline | hashing/vector | 1,000 / 0,900 | 1,000 / 0,900 |
| baseline | hashing/hybrid | 1,000 / 1,000 | 1,000 / 1,000 |
| baseline | semantic/vector e hybrid | 1,000 / 1,000 | 1,000 / 1,000 |
| paráfrases | hashing/vector e hybrid | 0,800 / 0,467 | 0,800 / 0,567 |
| paráfrases | semantic/vector e hybrid | 1,000 / 1,000 | 1,000 / 1,000 |

Os datasets são pequenos (5 documentos curtos), então servem para detectar regressões, não para
medir qualidade em artigos reais.

## Próximas melhorias planejadas

1. Observabilidade de latência, erros e tokens por consulta.
2. Leitura de PDF: ordem da primeira página e expoentes com o Docling (ver
   [limitações](#leitura-de-pdf-docling)).
3. Reranker: medir a versão quantizada do mmarco (119 MB, só ARM) e, com um dataset maior,
   ajustar um reranker para artigos científicos.
4. Ingestão fora da requisição: upload e sincronização da pasta como tarefa em segundo plano, com
   progresso na tela (hoje uma pasta com muitos PDFs novos segura a requisição, ou a subida da
   API, por minutos).
5. Conversas: impedir que a reescrita traduza a pergunta; conversas na CLI
   (`paper-rag ask --conversation`) e por usuário, se houver autenticação.
6. Geração com vários artigos: com a busca nova o trecho certo chega ao top-4 em 19 de 21
   perguntas de atribuição, mas o 1,5B acerta 6; medir o `qwen2.5:7b-instruct` como gerador e o
   cabeçalho do trecho no prompt. Na busca, testar um filtro por artigo quando a pergunta o nomeia.
