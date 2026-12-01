# DecisionRAG PoC — Japanese privacy law and guidelines × TypeSafe Jev

**English** | [日本語](README.ja.md)

A PoC that reproduces the method of [Retriever-Free Retrieval: Navigating Documents with Decision Models](https://arxiv.org/abs/2610.35868)
(DecisionRAG, Wan et al., 2026) on Japanese statutes and regulatory guidelines.

There is no BM25 or embedding retriever. **Jev (TypeSafe's decision model) walks down the document tree** to find the evidence,
and Claude writes the answer from the passages it finds.

## How it works

```
question
  ├─ Jev: judge the 131 groups (chapters, sections, …) — one Noul per candidate, 50 per request in parallel → top 8 groups
  ├─ Jev: judge the articles / sections under them                                                       → top 12
  ├─ Jev: judge the passages under those                                                                 → top 20
  ├─ Jev: rerank the top 10 with a Choice, plus a Noul asking "is the answer here at all?"
  └─ Claude: answer from the top 5 passages only, with citation labels
```

- At each level, one request carries the question and the descriptions of all candidates, and a Noul per candidate asks "does this contain information needed to answer?".
- Only the top k are expanded to the next level. Pruned candidates never come back (the paper's Algorithm 1).
- No embedding or lexical index is used at query time.

## Corpus (2,408 passages, ~680k characters)

| Type | Documents | Passages | Characters |
|---|---|---|---|
| Statutes (e-Gov API) | Act on the Protection of Personal Information (APPI) with its Cabinet Order and Rules; My Number Act and Cabinet Order; Next-Generation Medical Infrastructure Act with its Order and Rules; Act on Regulation of Transmission of Specified Electronic Mail and its Rules; Unauthorized Computer Access Act | 1,356 (one per paragraph) | ~240k |
| Guidelines (PPC PDFs) | APPI Guidelines: General Rules; Provision to Third Parties in Foreign Countries; Confirmation and Record-Keeping Obligations; Pseudonymously and Anonymously Processed Information | 664 (~600-character chunks) | ~240k |
| Q&A (PPC PDF) | Q&A on the APPI Guidelines | 388 (one Q&A pair each) | ~140k |

PPC = Personal Information Protection Commission, Japan's data protection authority. All documents are in Japanese.

The tree (131 groups → 946 articles / sections → 2,408 passages) follows each document's own structure.

| Type | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Statutes | Chapter / section | Article | Paragraph |
| Guidelines | Chapter | Section | ~600-character chunk |
| Q&A | Q chapter | Run of questions sharing a topic | One Q&A pair |

- Node descriptions are what Jev reads to decide whether to expand a node.
- Statute and guideline nodes are described by their headings and opening text; Q&A nodes list the gist of every question they contain.
- Guideline sections are located with the PDF's table of contents, because most heading numbers are lost in the extracted body text.

## Results (jev-1.14.0 / claude-opus-5-5, live runs)

### Retrieval

| Method | Description |
|---|---|
| **DecisionRAG** | Jev walks the document tree (this repository) |
| Long context | The whole corpus (~720k tokens) goes in Claude Opus 5.5's system prompt (prompt-cached); Claude lists up to 10 passages that answer the question |
| LLM rerank | Claude Opus 5.5 reads the top 30 vector-search results and orders the ones that answer |
| Hybrid | Top 100 each from BM25 and vector search, fused with RRF (Reciprocal Rank Fusion, k=60) |
| Vector | Cosine similarity over OpenAI `text-embedding-3-large` |
| BM25 | BM25 over character bigrams |

- All methods retrieve the same units (paragraph for statutes, ~600 characters for guidelines, one pair for Q&A).
- Vector search embeds "label + heading + text". Even the longest passage fits the embedding model's input limit, so nothing is truncated.
- Long context and LLM rerank can also answer "nothing here answers the question".
- Two question sets are used.
  - **Held-out set (81 questions)**: never looked at during development. Treat these numbers as the reference.
  - **Dev set (110 questions)**: used for checks during development. To save cost, the two LLM methods were run on the held-out set only.
- Gold labels come from judging the top 10 of every compared method (see "How the eval sets were built").

**Held-out set (81 questions)**

| | n | Metric | DecisionRAG | Long context | LLM rerank | Hybrid | Vector | BM25 |
|---|---|---|---|---|---|---|---|---|
| Single gold | 24 | Hit@1 | 0.96 [0.80, 0.99] | **1.00** | 0.96 | 0.62 | 0.62 | 0.46 |
| | | Recall@5 | 0.96 | **1.00** | 0.96 | 0.88 | 0.83 | 0.79 |
| | | MRR@10 | 0.96 | **1.00** | 0.96 | 0.72 | 0.71 | 0.62 |
| Multiple gold (2–20, median 5) | 39 | Hit@1 | 0.95 [0.83, 0.99] | 0.97 | **1.00** | 0.56 | 0.69 | 0.51 |
| | | Recall@5 (share of gold in the top 5) | 0.51 | **0.62** | 0.60 | 0.37 | 0.41 | 0.27 |
| | | AllGold@10 (every gold in the top 10) | 0.13 | **0.31** | **0.31** | 0.13 | 0.13 | 0.03 |
| | | nDCG@10 | 0.67 | **0.77** | 0.76 | 0.47 | 0.53 | 0.35 |
| No gold | 18 | Correctly declined | 15/18 | **18/18** | **18/18** | cannot decline | cannot decline | cannot decline |
| Has gold | 63 | Wrongly declined | 0/63 | 0/63 | 1/63 | – | – | – |

**Dev set (110 questions)**

| | n | Metric | DecisionRAG | Hybrid | Vector | BM25 |
|---|---|---|---|---|---|---|
| Single gold | 38 | Hit@1 | **0.95** | 0.82 | 0.71 | 0.74 |
| | | Recall@5 | **0.95** | 0.92 | **0.95** | 0.84 |
| Multiple gold | 47 | Hit@1 | **0.96** | 0.62 | 0.70 | 0.55 |
| | | Recall@5 | **0.70** | 0.46 | 0.49 | 0.35 |
| | | AllGold@10 | **0.51** | 0.23 | 0.34 | 0.15 |
| | | nDCG@10 | **0.82** | 0.56 | 0.61 | 0.41 |
| No gold | 25 | Correctly declined | 18/25 | cannot decline | cannot decline | cannot decline |

([ ] = Wilson 95% confidence interval)

### Retrieval time and cost

Measured on the 81 held-out questions (Apple M3 Pro, connecting from Japan).

| Method | Median | p90 | API calls | Cost per query | Per 1,000 queries |
|---|---|---|---|---|---|
| DecisionRAG | 0.81 s | 0.87 s | ~9 Jev | $0.0045 | $4.45 |
| Long context | 2.09 s | 4.78 s | 1 Claude (~720k tokens, cache read) | $0.19 | ~$150–190 |
| LLM rerank | 1.80 s | 2.29 s | 1 embedding + 1 Claude (~10k tokens) | $0.046 | $45.6 |
| Hybrid | 0.17 s | 0.20 s | 1 embedding | $0.000013 | $0.013 |
| Vector | 0.14 s | 0.16 s | 1 embedding | $0.000013 | $0.013 |
| BM25 | 0.03 s | 0.03 s | none | $0 | $0 |

- DecisionRAG, vector, hybrid and BM25 were timed one question at a time with caches bypassed.
- The two LLM methods ran 4–6 questions concurrently; each API call was timed on its own.
- Long context's cost is the average over 81 questions, including one $3.59 cache write. While the cache is warm a query costs ~$0.145. The cache expires after 5 idle minutes, and each gap pays the ~$3.6 write again.

**One-off preparation (whole corpus)**

| Method | Time | Cost |
|---|---|---|
| DecisionRAG | The tree is built inside `ingest`, with no API calls | $0 |
| Long context | None (but needs the cache write above) | – |
| Vector, hybrid, LLM rerank | Embedding 2,408 passages (~860k tokens) took 20.8 s | $0.11 |
| BM25 | 0.13 s | $0 |

- Prices are computed from the token counts the APIs return:
  - Jev (jev-1.14.0): $0.042 per million input tokens (output is free)
  - `text-embedding-3-large`: $0.13 per million tokens
  - Claude Opus 5.5: per million tokens, input $4, cache write $5, cache read $0.20, output $20
- Most of DecisionRAG's time is the round trips of Jev requests, one level after another. A level with more than 50 candidates is sent as parallel requests, so time depends mostly on tree depth, not corpus size.
- With answer generation included, generation dominates end-to-end time (Claude, median 8.6 s).

### Doubling the corpus

The corpus was grown ~2.1x (4,045 passages, ~1.45M characters, ~1.5M tokens) and the same comparison was run on the 81 held-out questions.

- The added documents are the PPC's sector-specific and public-sector guidelines and Q&A: finance-sector guideline, Q&A for financial institutions, medical and nursing-care guidance and its Q&A, guidelines and Q&A for administrative organs, and the explanations of the telecommunications and postal-sector guidelines.
  - Each restates the points of the General Rules for one field, so the test doubles the corpus with passages that are similar but not the same.
- **Long context no longer fits a 1M-token window.** The corpus is split by whole documents into two shards (~740k and ~760k tokens) that are queried in parallel. Claude then reranks the passages both shards picked (`ShardedLongContext` in [index/llm.py](src/decision_rag/index/llm.py)). If both shards find nothing, the question is declined.
- Gold labels were extended by judging, the same way, the passages from the new documents that the methods now ranked high (`extend-judgements`).
  - Gold passages grew from 247 to 416, and 46 of the 81 questions now also have gold in the new documents. As a result, 12 questions moved from single to multiple gold and 2 from no gold to multiple gold.
  - More gold per question lowers Recall@5 mechanically, so read the effect of scale mainly from Hit@1 and nDCG@10.

**Accuracy (all questions with gold: original 63 → doubled 65)**

| Method | Hit@1 | nDCG@10 | Correctly declined |
|---|---|---|---|
| DecisionRAG | 0.95 → 0.92 | 0.78 → 0.67 | 15/18 → 13/16 |
| Long context (2 shards when doubled) | 0.98 → 0.98 | 0.86 → **0.87** | 18/18 → 16/16 |
| LLM rerank | 0.98 → **1.00** | 0.83 → 0.77 | 18/18 → 16/16 |
| Hybrid | 0.59 → 0.65 | 0.59 → 0.56 | cannot decline |
| Vector | 0.67 → 0.66 | 0.62 → 0.54 | cannot decline |
| BM25 | 0.49 → 0.48 | 0.47 → 0.43 | cannot decline |

Breakdown on the doubled corpus (12 single gold, 53 multiple gold):

| | Metric | DecisionRAG | Long context | LLM rerank | Hybrid | Vector | BM25 |
|---|---|---|---|---|---|---|---|
| Single gold (12) | Hit@1 | **1.00** | **1.00** | **1.00** | 0.58 | 0.58 | 0.42 |
| Multiple gold (53) | Hit@1 | 0.91 | 0.98 | **1.00** | 0.66 | 0.68 | 0.49 |
| | Recall@5 | 0.39 | **0.59** | 0.51 | 0.36 | 0.34 | 0.27 |
| | AllGold@10 | 0.11 | **0.47** | 0.26 | 0.15 | 0.08 | 0.09 |
| | nDCG@10 | 0.59 | **0.84** | 0.72 | 0.50 | 0.49 | 0.37 |
| Has gold (65) | Wrongly declined | 0/65 | 1/65 | 1/65 | – | – | – |

**Time and cost per query (original → doubled)**

| Method | Median | p90 | Cost | API calls |
|---|---|---|---|---|
| DecisionRAG | 0.81 s → 0.89 s | 0.87 s → 0.96 s | $0.0045 → $0.0060 | Jev 9.4 → 11.1 |
| Long context | 2.09 s → 4.26 s | 4.78 s → 20.1 s | $0.19 → $0.41 | Claude 1 → 3 (2 shards + 1 merge) |
| LLM rerank | 1.80 s → 1.65 s | 2.29 s → 2.14 s | $0.046 → $0.052 | unchanged |
| Hybrid / Vector / BM25 | 0.17 / 0.14 / 0.03 s → 0.22 / 0.16 / 0.05 s | – | unchanged | unchanged |

- Long context's cache write went from $3.59 to $7.51 (both shards together). With a warm cache a query costs ~$0.32, about 2.2x the original.
- Each shard call has a median of 2.1 s, the same as the single call on the original corpus. The total is slower because it waits for the slower shard and then adds the merge call (median 1.7 s). Calls of ~750k tokens occasionally take 20–50 s, and more shards make that tail more likely to hit.
- Pre-computing embeddings went from 20.8 s / $0.11 (2,408 passages) to 39.8 s / $0.23 (4,045 passages).

### Generation (60 dev-set questions: 45 with gold, 15 without; retrieval by DecisionRAG)

| Metric | Result |
|---|---|
| Key-point coverage (mean over all key points; partial = 0.5) | 0.94 |
| Answers covering every key point | 37/45 (0.82) [0.69, 0.91] |
| Answers with no unsupported claim (has gold) | 42/45 (0.93) |
| "Cannot answer" on a question that has gold | 1/45 |
| Gold passage passed to the generator | 44/45 |
| Gold passage cited, when it was passed | 44/44 |
| "Cannot answer" on a question with no gold | 15/15 |
| Answers with no unsupported claim (no gold) | 14/15 |
| Every citation label matches a passed passage | 46/47 |
| Latency (generation only, p50 / p90) | 8.6 s / 12.1 s |
| Cost per answer (Claude) | $0.025 |

## Analysis

- **Methods that read the question together with the documents take the top places**
  - The top three (DecisionRAG, long context, LLM rerank) all read the question and the candidates together at query time and judge "does this answer it?".
  - The three that compare precomputed vectors or term matches (hybrid, vector, BM25) reach only 0.46–0.62 Hit@1 on single-gold questions. The gold is often in their top 5, but they cannot pick out the one passage that actually answers among passages on the same topic.
- **On accuracy alone, long context and LLM rerank match or beat DecisionRAG**
  - On single-gold questions the three are close (0.96–1.00).
  - On multiple-gold questions, the share of gold in the top 5 is 0.62 for long context and 0.60 for LLM rerank, above DecisionRAG's 0.51.
  - Both LLM methods also declined 18/18 no-gold questions (DecisionRAG 15/18).
- **DecisionRAG's strength is cost and speed**
  - Per query it costs about a tenth of LLM rerank and a fortieth of long context, at about half the time.
  - Per 1,000 queries: DecisionRAG $4.5, LLM rerank $46, long context $150–190.
  - The accuracy gap shows mainly on multiple-gold questions. For high query volumes DecisionRAG fits; to minimize misses on a few questions, the LLM methods fit.
- **As the corpus grows, long context keeps its accuracy but gets more expensive and slower**
  - The original corpus (~720k tokens) only just fit the 1M-token window; the doubled one did not and had to be split.
  - Splitting did not hurt accuracy, and on multiple-gold questions it recovered the most gold (AllGold@10 0.47), because each shard proposes up to 10 candidates and the merge reranks them all.
  - In exchange, cost per query rose 2.2x ($0.41) and the p90 wait 4x (20 s). Cost keeps growing roughly in proportion to corpus size.
  - Each cache expiry pays the write again (~$7.5 on the doubled corpus), and it sometimes names passage IDs that do not exist (4 on the original corpus, 1 on the doubled one).
- **DecisionRAG's cost grows slowly; its accuracy drops a little**
  - With 2.1x the documents, cost rose 1.35x and time 1.1x. More top-level groups mean more Jev calls, but lower levels only expand the top k.
  - It ranked the gold first on 12/12 single-gold questions. On multiple-gold questions it missed more (nDCG@10 0.78 → 0.67): there are more similar groups, but the number kept per level (top 8 groups, 12 articles / sections) is unchanged, so more branches that hold gold get pruned.
  - Possible adjustments: keep more candidates per level as the corpus grows, or add vector-search candidates at the last step.
- **DecisionRAG does not recover all the gold**
  - On the held-out multiple-gold questions (223 gold passages), 127 were in DecisionRAG's top 10.
  - Adding vector search's top 10 raises that to 161 (long context 141, LLM rerank 133).
  - Passages pruned from the tree cannot come back, so adding vector-search candidates to the final judging step (the paper's "DecisionRAG + dense candidates") looks promising.
- **Hybrid search does not help on this corpus**
  - It beats BM25 on single-gold questions, but on multiple-gold questions it falls below vector search alone (Hit@1 0.56 vs 0.69).
  - Character-bigram BM25 ranks badly on paraphrased questions, and RRF can drag good vector candidates down with it.
- **Node descriptions drive performance**
  - Pruned nodes never come back, so a level-1 description that does not reflect its contents drops the right chapter entirely.
  - Topic names alone do not reveal what a Q&A chapter covers, so its description lists the gist of every question in it.
  - The paper also names poorly described document structures as a limitation.
- **Generation failures mostly come from retrieval**
  - When the gold passage is passed, the answer cites it (44/44).
  - Without evidence it says it cannot answer rather than guessing.
  - Remaining issues are citation-format drift (labels like `【同 [6]】`, "ibid.") and occasional general-knowledge additions.

### Limitations

- Gold labels are Claude (Opus 5.5) judgments; human review covered only a sample.
  - Long context and LLM rerank use the same Claude Opus 5.5, so they may share the judge's tendencies and be favored.
- Candidates for gold are the pooled top 10 of all compared methods. Gold that no method retrieved is never counted, so recall may be overestimated.
- The sets have tens of questions each, so confidence intervals are wide.
- Only one embedding model was tested; no Japanese-specific embedding model or dedicated cross-encoder reranker.
- The two LLM methods ran on the held-out set only. The generation eval uses dev-set questions with DecisionRAG retrieval only, and each configuration ran once.
- The paper used Jev 1.13; this repository uses 1.14. The corpus is also smaller than the paper's (thousands to 2.68M paragraphs), so the results may not carry over to much larger corpora.
- The doubled-corpus test ran once. The sharded long context's merge and the gold labels both use Claude Opus 5.5, so the judge bias above applies there too.

## How the eval sets were built

### Retrieval (`data/eval/retrieval_set.jsonl`, `data/eval/heldout_retrieval_set.jsonl`)

1. **Draft questions** (Claude)
   - **Single**: one question from one passage, in four styles (plain, paraphrased, specific detail, business scenario), asking about a case, condition or number that only that passage states.
   - **Multiple**: from a guideline or Q&A passage and the article it cites (e.g. APPI Article 27(1)), a question that needs both.
   - **No gold**: questions outside the corpus from seven angles (foreign law, other areas of law, sector laws not included, local ordinances, numbers the statutes do not set, statistics, product choice).
2. **Pool**: DecisionRAG's top 10, BM25's top 10 and the source passage.
3. **Judge**: Claude labels each pooled passage as answers / related / unrelated.
4. **Label**: by the number of "answers" passages (0 → no gold, 1 → single, 2+ → multiple).
   - The category comes from the judgments, not the drafting intent. In this corpus guidelines cite articles and the Q&A covers the same points, so many questions drafted as single turn out to have several gold passages.
5. **Extend**: passages in the top 10 of each compared method (vector, hybrid, LLM rerank, long context) and the current DecisionRAG that were never judged are judged the same way, and labels are updated (`uv run decision-rag extend-judgements`).
   - This keeps a method from being scored wrong for gold that the original pool missed.
6. **The held-out set** uses a different random seed from the dev set and shares no passages or questions with it.

### Generation (`data/eval/generation_set.jsonl`)

- 60 questions from the dev set. For each question with gold, Claude writes 1–4 key points and a reference answer from the gold passages only.
- The file contains key points derived from the gold passages, so it is not in the repository. Rebuild it with `uv run decision-rag build-generation-set` (~$0.6 of Claude).
- Grading has two parts:
  - **Claude**: each key point covered / partial / missing; a list of claims not supported by the context; whether the answer declines.
  - **Code**: whether citation labels match the passed passages, and whether the gold passage is cited.

## Usage

```bash
export UV_NO_EDITABLE=1
```

```bash
uv sync
```

```bash
cp .env.example .env
```

Set `TYPESAFE_API_KEY` and `ANTHROPIC_API_KEY` in `.env`. To compare with vector and hybrid search, also set `OPENAI_API_KEY` (without it, only BM25 is compared).

```bash
uv run decision-rag ingest
```

```bash
uv run decision-rag ask "お客さんの名簿を、知り合いの会社に勝手に渡してもいいですか？" --trace
```

(The example asks: "May I hand my customer list to an acquaintance's company without asking?" Questions and answers are in Japanese.)

```bash
uv run decision-rag eval-retrieval data/eval/heldout_retrieval_set.jsonl
```

```bash
uv run decision-rag bench-retrieval --index-build
```

```bash
uv run decision-rag run-llm-baselines data/eval/heldout_retrieval_set.jsonl
```

This runs the two LLM methods (~$19 for 81 questions). Results are saved to `data/eval/llm_runs/` and are picked up by later `eval-retrieval` and `extend-judgements` runs.

To run the doubled-corpus comparison, use a separate data directory with the same commands (~$38 for the two LLM methods).

```bash
DATA_DIR=data/x2 uv run decision-rag ingest --sector
```

```bash
DATA_DIR=data/x2 uv run decision-rag run-llm-baselines data/x2/eval/heldout_retrieval_set.jsonl
```

```bash
DATA_DIR=data/x2 uv run decision-rag eval-retrieval data/x2/eval/heldout_retrieval_set.jsonl
```

```bash
uv run decision-rag build-generation-set
```

```bash
uv run decision-rag eval-generation --run-name my-run
```

```bash
uv run decision-rag serve
```

`POST /v1/answers` with `{"question": "..."}` returns the navigation result and the answer.

- To rebuild the retrieval eval set, run `uv run decision-rag build-retrieval-set` (~$10 of Claude for ~110 questions).
- Every Claude and Jev call is recorded on disk, keyed by the request (`data/claude_cache/`, `data/jev_cache/`). Re-running the same request is free, and every judgment can be inspected later.

> On this Mac, files in `.venv` get the macOS hidden flag, and Python 3.11.12+ skips hidden
> `.pth` files from editable installs. `UV_NO_EDITABLE=1` switches to a regular install to avoid this.

## Layout

| File | Role |
|---|---|
| [ingest/egov.py](src/decision_rag/ingest/egov.py), [ingest/ppc.py](src/decision_rag/ingest/ppc.py) | Ingest statute JSON and PPC PDFs (sections located via the table of contents; Q&A split into pairs) |
| [navigation/tree.py](src/decision_rag/navigation/tree.py) | Document tree |
| [navigation/navigator.py](src/decision_rag/navigation/navigator.py) | The paper's Algorithm 1 (keep the top k per level, then rerank with a Choice) |
| [navigation/generate.py](src/decision_rag/navigation/generate.py) | Answer generation with Claude |
| [index/dense.py](src/decision_rag/index/dense.py) | Vector search (OpenAI embeddings) and hybrid search (RRF) |
| [index/llm.py](src/decision_rag/index/llm.py) | LLM rerank and long context, including sharded long context (Claude) |
| [evals/retrieval_set.py](src/decision_rag/evals/retrieval_set.py) | Retrieval eval set (draft → pool → judge → extend) |
| [evals/generation.py](src/decision_rag/evals/generation.py) | Generation eval set, runs and grading |
| [questions.py](src/decision_rag/questions.py) | All question wording sent to Jev, and the navigation budget (`NAV_BUDGET`) |
| [jev/client.py](src/decision_rag/jev/client.py) | Jev calls; records and replays every request, and raises on failure |

[decisions/](src/decision_rag/decisions/) also has a sample that turns Jev judgments into legal conclusions with truth tables (whether a third-party provision is allowed, whether a breach must be reported): the `decide` / `eval-decisions` commands.

## Tests

```bash
uv run pytest
```

No API keys needed.

## Data sources and redistribution

This repository contains only source code and the eval questions with gold passage IDs (`data/eval/*.jsonl`, `data/x2/eval/*.jsonl`).
It does not contain the text of the statutes, guidelines or Q&A. `uv run decision-rag ingest` downloads them from the official sources on your machine.

| Data | Source | Notes |
|---|---|---|
| APPI and 7 other statutes | [e-Gov Law Search / Law API v2](https://laws.e-gov.go.jp/) (Digital Agency) | Statutes are not subject to copyright (Copyright Act, Article 13) |
| APPI Guidelines, 4 volumes (General Rules; Provision to Third Parties in Foreign Countries; Confirmation and Record-Keeping Obligations; Pseudonymously and Anonymously Processed Information) | [Personal Information Protection Commission](https://www.ppc.go.jp/personalinfo/legal/) | The version current at download time (file names in [ingest/ppc.py](src/decision_rag/ingest/ppc.py)) |
| Q&A on the APPI Guidelines | [Personal Information Protection Commission](https://www.ppc.go.jp/personalinfo/faq/APPI_QA/) | Same as above |
| Sector-specific and public-sector guidelines and Q&A (doubled-corpus test only: finance sector, Q&A for financial institutions, medical and nursing-care guidance and Q&A, guidelines and Q&A for administrative organs, explanations of the telecommunications and postal-sector guidelines) | [Personal Information Protection Commission](https://www.ppc.go.jp/personalinfo/legal/guidelines/) | Same as above |
| Eval questions and gold labels | Created in this repository with Claude (claude-opus-5-5) | See "How the eval sets were built" |

**About the PPC content**

- Under the [PPC website's terms of use](https://www.ppc.go.jp/notice/kiyaku/), its content may be used on terms compatible with the Public Data License (Version 1.0) (PDL1.0).
  - The conditions are to credit the source and, when content is edited or processed, to say so.
- Some eval questions in this repository (`data/eval/retrieval_set.jsonl`, `data/eval/heldout_retrieval_set.jsonl`) are derivatives created with Claude from the following materials (used on December 1, 2026). The attributions are kept in the original Japanese form that PDL1.0 asks for.
  - 出典：「個人情報の保護に関する法律についてのガイドライン」（通則編、外国にある第三者への提供編、第三者提供時の確認・記録義務編、仮名加工情報・匿名加工情報編）（個人情報保護委員会）（https://www.ppc.go.jp/personalinfo/legal/）を加工して作成
  - 出典：「「個人情報の保護に関する法律についてのガイドライン」に関するQ&A」（個人情報保護委員会）（https://www.ppc.go.jp/personalinfo/faq/APPI_QA/）を加工して作成
- The gold labels of the doubled-corpus test (`data/x2/eval/heldout_retrieval_set.jsonl`) also contain passage IDs from the following materials.
  - 出典：「金融分野における個人情報保護に関するガイドライン」「金融機関における個人情報保護に関するQ&A」「医療・介護関係事業者における個人情報の適切な取扱いのためのガイダンス」及び同Q&A、「個人情報の保護に関する法律についてのガイドライン（行政機関等編）」及び同Q&A、「電気通信事業における個人情報等の保護に関するガイドラインの解説」「郵便事業分野における個人情報保護に関するガイドラインの解説」（個人情報保護委員会）（https://www.ppc.go.jp/personalinfo/legal/）を加工して作成
- These questions and answers were not created by the PPC.

**About API outputs**

- Outputs of Jev, Claude and OpenAI (`data/jev_cache/`, `data/claude_cache/`, `data/llm_cache/`, `data/embeddings/`) are not in the repository.
- TypeSafe's [Master Customer Agreement](https://typesafe.ai/legal/mca) prohibits using outputs to distill models or train imitation models (2.3(b)). Do not use this repository's eval data or results for those purposes.

Derived files that contain document text (`data/corpus.jsonl`, `data/tree.json`, `data/eval/*_review.md`, `data/eval/generation_set.jsonl`, and everything under `data/x2/` except `data/x2/eval/`) are excluded with `.gitignore` to keep the repository small.
They can be rebuilt with `ingest` and the `build-*` commands. If you publish them, credit the sources above and note that they were processed.

The method is an independent implementation based on Wan et al. (2026) and is not affiliated with the paper's authors or TypeSafe.

## License

Source code is under the [MIT License](LICENSE). Statute text is not subject to copyright. PPC content is under PDL1.0, as described above.

This is a technical PoC, not legal advice.
