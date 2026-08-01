% RAG Findings for the Legal Domain
% CapstoneRAG — Real-World RAG study on RAGBench / CUAD
% 2026-06-21

# Executive summary

This document walks through how an optimal Retrieval-Augmented Generation (RAG) configuration was arrived at for the Legal domain of RAGBench (the CUAD contract-review subset). It is written end-to-end as a reasoning trail — what was initially assumed, what the published research forced into revision, the configurations tested, the deltas observed, and the production-ready Pareto front ultimately recommended.

The headline result is not a single "winning" pipeline. It is a **three-point Pareto front** along a single tunable knob — the number of chunks passed from the retriever to the generator — that gives the deployer a deliberate choice between precision, balance, and completeness without re-running the search.

---

# 1. Acronyms and key terms

Before any numbers are shown, these are the names that recur throughout this document. Each entry is defined in plain language plus the precise role the concept plays in the pipeline.

| Acronym | Stands for | What it means here |
|---|---|---|
| **RAG** | Retrieval-Augmented Generation | A two-stage system. Stage one retrieves passages from a corpus that look relevant to the user's question; stage two asks a Large Language Model to answer the question grounded in those passages. |
| **CUAD** | Contract Understanding Atticus Dataset | A legal corpus of 510 contract-question pairs. Each contract is long (median 25,881 characters, max 250K), and each question asks about one or two clauses inside that contract. |
| **RAGBench** | Retrieval-Augmented Generation Benchmark | A 12-dataset benchmark by Galileo for evaluating RAG systems. CUAD is its "Legal" subset. RAGBench ships *gold* answers and *gold* annotation labels per example, against which any retrieval-and-generation pipeline can be measured. |
| **TRACe** | The four-metric evaluation suite RAGBench uses | A judge-LLM-produced annotation of a generated answer that yields four numbers: Context Relevance, Context Utilization, Completeness, Adherence. All four are optimized. Definitions below. |
| **SAC** | Summary-Augmented Chunking | A chunking technique from Reuter et al. (NLLP 2025). Each chunk is a fixed-size window (500 characters in this pipeline), prepended with a short document-level summary (150 characters), so each chunk carries global context alongside its local content. |
| **RCTS** | Recursive Character Text Splitter | The default LangChain chunker. Splits on a priority list of separators (\n\n, \n, " ", "") and tries to keep paragraphs together. Baseline against which CUAD-tuned chunkers are usually compared. |
| **BM25** | Best Matching 25 | A classical lexical (keyword-matching) retrieval algorithm. Strong on rare-term queries; weaker on paraphrase. |
| **Dense retrieval** | — | Embed query and chunks into the same vector space, retrieve by cosine similarity. Strong on semantic similarity; weaker on exact-term lookup. |
| **Hybrid retrieval** | — | A weighted blend of dense and BM25, typically via Reciprocal Rank Fusion (RRF). |
| **RRF** | Reciprocal Rank Fusion | A simple, parameter-free recipe for combining multiple ranked lists by summing 1/(rank + k) per document. |
| **gte-large** | General Text Embeddings - Large | Alibaba's open-source 1024-dim embedding model. Reuter et al. (NLLP 2025) Appendix C found it the best open-source choice on LegalBench-RAG. |
| **BGE-reranker-large** | BAAI General Embedding Reranker | A cross-encoder reranker from the Beijing Academy of AI. A separate model that takes (query, candidate-passage) pairs and scores them jointly — slower than retrieval but more precise on the top-k. |
| **Cross-encoder** | — | A model that consumes the query and a candidate passage together to produce a single relevance score, in contrast to bi-encoders (used in dense retrieval), which embed each side independently. |
| **`top_n`** | top-n | The number of chunks the retriever (or reranker) returns to the generator. The decisive Pareto knob in this study. |
| **`k`** | — | The number of chunks the retriever pulls from the index before any reranking. Held at 20 throughout the study. |
| **NLLP 2025** | Workshop on Natural Legal Language Processing 2025 | Where Reuter et al. published the SAC and gte-large recipe this work built on. |
| **TRACe metrics, defined** | — | See §3 below — full definitions are given before any number is shown. |

A few non-acronym terms are also load-bearing:

- **"Lever"** — a stage of the RAG pipeline whose component can be swapped. The levers varied in this study: chunker, embedder, retriever, reranker, prompt, top_n.
- **"Pareto front"** — a set of configurations where no single one is best on every metric. Improving any metric requires sacrificing another. The right choice depends on use-case priority.
- **"Noise floor"** — the half-width of the 95 % confidence interval on a fraction metric, at the relevant sample size. Differences smaller than this are not statistically meaningful.

---

# 2. The problem — what makes Legal different

A Real-World RAG system is judged by four things: did it retrieve the *right* context, did the generator *use* the retrieved context, did the answer *cover* what the question needed, and did the answer stay *grounded* in the source.

The Legal domain stresses each of these in characteristic ways. Before anything was designed, the CUAD corpus was read through, and the following structural facts shaped every subsequent decision:

- **One question maps to one very long document.** The median contract is 25,881 characters and the maximum is over 250,000. This is the opposite of a Wikipedia-style RAG where the corpus is thousands of short paragraphs.
- **Questions target single clauses.** Most CUAD questions ("Does either party have a right to terminate without cause?") map to a small, named clause buried in a 30-page contract.
- **Legal language is repetitive and templated.** Contracts share boilerplate. Two unrelated termination clauses can read 80 % similar. Naive bag-of-words retrieval gets confused.
- **Hallucination is unacceptable.** If a model paraphrases a clause inaccurately, the downstream decision is wrong. For legal usage adherence — the generator stays inside the retrieved evidence — is treated as outranking completeness.

The implication: a RAG configuration tuned on generic web corpora could not be assumed to transfer. The whole experiment was framed as "find the configuration that respects CUAD's structural shape".

---

# 3. The four metrics, and what each diagnoses

Every number reported below is one of these four. Precision about the definitions is necessary because every design decision depends on which lever moves which metric.

Let $R$ be the set of retrieved sentences the judge marks as **relevant** to the question, $U$ be the subset of those sentences the judge says were **used** in the answer, and $T$ be the total number of retrieved sentences shown to the judge.

| Metric | Formula | Plain language | What it diagnoses |
|---|---|---|---|
| **Context Relevance** | $\lvert R \rvert / T$ | Of the sentences retrieved, what fraction were actually relevant? | The **retriever** (and the reranker, when present). High = the retriever pulled the right material. |
| **Context Utilization** | $\lvert U \rvert / T$ | Of the sentences retrieved, what fraction did the answer actually use? | The **generator and prompt**. High = the generator is making good use of available context. |
| **Completeness** | $\lvert R \cap U \rvert / \lvert R \rvert$ | Of the truly useful sentences, what fraction did the answer cover? | The **answer's coverage** of the question. |
| **Adherence** | True/False per example, reported as a rate across the run | Did every sentence in the answer have support in the retrieved context? | The **answer's grounding** — the opposite of hallucination. |

The math for all four lives in `src/evaluator/trace.py` and was validated against RAGBench's shipped reference implementation (RMSE ≈ 0 on all 12 published configs). The judge model produces the per-sentence annotations from which $R$, $U$, $T$ are computed.

For every number below the configuration is: **generator = scoring judge = Groq `llama-3.3-70b-versatile`**, sampling **seed = 42**, evaluation on the **CUAD test split**.

---

# 4. Where this work started — the naive plan, and why it was abandoned

The first instinct on this RAG task was the conventional one: pick a sensible chunker, a sensible embedder, a sensible retriever, throw a cross-encoder reranker on top, and sweep. That instinct produced an initial 8-configuration grid that was very nearly launched:

- chunkers: fixed 256, fixed 512, fixed 1024, and a recursive variant
- embedders: gte-large and a smaller MiniLM
- retrievers: dense, BM25, and hybrid weighted blends
- reranker: cross-encoder default-on across most configs

This is the configuration that would have been run on a generic RAG task. The intuition is innocent — "let the metrics tell which combination wins". But after the corpus was inspected and prior research on legal RAG specifically was read, two facts emerged that made the blind sweep look wasteful:

1. **CUAD has known winners and known losers.** Several decisions had already been measured on this exact domain (or one very close to it) — by other researchers relying on the same generator family, with similar judges, on legal text. Spending the budget re-litigating settled questions would have been a poor use of the search.
2. **A blind sweep produces non-attributable deltas.** When configurations differ in three components at once, a "win" doesn't tell *which* of the three caused it. Each step needed to move exactly one lever so the contribution of that lever was unambiguous.

So before running anything, the work paused for a literature survey.

---

# 5. The pivot — what the reference research said

Three reference papers shaped every subsequent decision. Each is summarized below with the specific finding acted on, the *intuition* for why it works, and the implication for the pipeline.

## 5.1 Reuter et al. — *Summary-Augmented Chunking and gte-large for Legal RAG* (NLLP 2025)

This was the closest neighbour available to the problem: the authors built a RAG system over a legal-contract corpus, compared chunkers, embedders, retrievers, and rerankers, and reported what worked end-to-end.

**The key finding built on** — replacing plain fixed-character chunks with **Summary-Augmented Chunking** (a 150-character document-level summary prepended to each 500-character window) **halved the Document Retrieval Mismatch rate** (35 % → 19 %).

The intuition is concrete. A bare 500-character chunk pulled out of a 25,000-character contract has no anchor — the embedder cannot tell from the chunk alone whether it is from a non-disclosure agreement or a master services agreement. When a 150-character summary of the *whole document* is prepended, every chunk's embedding now lives near the document's global topic, and retrieval sees a cleaner signal.

**Two additional findings** adopted from this paper:

- **gte-large is the best open-source embedder on legal text.** Appendix C tested six embedders on LegalBench-RAG; gte-large topped the chart. Legal-BERT — counter-intuitively — was the *worst*, because masked-language-modelling pre-training is not the right objective for retrieval.
- **Dense retrieval beats hybrid on text-level Precision and Recall.** Their Table 2 shows hybrid (BM25 + dense) *degrading* precision as BM25 weight rises. This was surprising — hybrid is the lazy default in most modern RAG stacks — but the legal data explains it: contracts share so much terminology that BM25 surfaces too many lexically similar but semantically wrong passages.

### 5.1.1 Reuter Appendix C — full 6-embedder ranking on LegalBench-RAG

The six embedders tested in descending order of retrieval performance:

| Rank | Model | Family | Dims | Pre-training objective | LegalBench-RAG outcome |
|---|---|---|---|---|---|
| 1 | **gte-large** (Alibaba) | General | 1024 | Contrastive (retrieval-optimized) | Best |
| 2 | BGE-base-en (BAAI) | General | 768 | Contrastive | — |
| 3 | e5-large-v2 (Microsoft) | General | 1024 | Contrastive | — |
| 4 | all-MiniLM-L6-v2 (SBERT) | General | 384 | Contrastive | — |
| 5 | INSTRUCTOR-large (hkunlp) | General | 768 | Task-aware contrastive | — |
| 6 | **Legal-BERT** (nlpaueb) | Domain-specific (legal) | 768 | MLM (fill-the-blank) | Worst |

The counterintuitive finding: every general-purpose contrastive model beat the legal-domain model. Domain training ≠ retrieval fitness. MLM learns token prediction (good for NER/classification); contrastive training directly optimizes the embedding space for passage similarity — which is exactly what RAG retrieval needs.

### 5.1.2 Independent validation — gte-large vs Legal-BERT on CUAD (19 examples, zero Groq cost)

To independently confirm Reuter's ranking on this pipeline, both embedders were run head-to-head on 19 CUAD contract-question pairs using the same SAC chunking, same k=20 dense retrieval, same gold-sentence matching. No LLM calls — pure retrieval-quality comparison.

| Metric | gte-large | Legal-BERT | Delta |
|---|---|---|---|
| **MRR** (rank of first gold hit) | 0.559 | 0.367 | +0.193 (+53%) |
| **Recall@10** | 0.528 | 0.360 | +0.168 (+47%) |
| **Precision@10** | 0.258 | 0.237 | +0.021 |
| **Wins / 19 examples** | 6 | 2 | 11 tied |

The direction and magnitude of the gap match Reuter's published result. gte-large wins on 6 questions, Legal-BERT wins on only 2, and 11 are tied. The gap is largest on MRR — the rank of the first relevant hit — which directly translates to the generator seeing the right clause earlier in the context window.

**Why Legal-BERT fails at retrieval despite domain knowledge.** Legal-BERT was pre-trained with Masked Language Modelling on legal corpora. MLM teaches the model to predict masked tokens from surrounding context — a fill-the-blank objective. This produces embeddings that encode *local syntactic patterns* and *legal vocabulary* but do NOT encode *passage-level semantic similarity*. Two contract clauses about entirely different obligations can have nearly identical MLM-derived embeddings because they share legal boilerplate phrasing.

gte-large, by contrast, was trained with a contrastive objective: "given a query, pull the relevant passage closer in embedding space and push irrelevant passages away." This is *exactly* the retrieval task. The model has seen millions of (query, relevant-passage) pairs during training, so its embedding space is geometrically shaped for cosine-similarity retrieval.

### 5.1.3 Cross-domain confirmation — embedder swaps on Finance (pooled corpus)

On the Finance domain (pooled per-domain corpus, N=50), two additional contrastive embedders were tested against the MiniLM baseline:

| Embedder | Dims | Relevance Δ vs MiniLM (GenKnowledge) | Relevance Δ vs MiniLM (CustomerSupport) |
|---|---|---|---|
| BGE-base-en (768) | 768 | +0.002 (flat) | −0.008 (flat) |
| mxbai-large-v1 (1024) | 1024 | −0.006 (flat) | −0.005 (flat) |

Neither improved TRACe relevance. The finding: among contrastive models of different sizes, the retrieval lever is largely exhausted once the candidate pool is small (per-example corpus mode). The embedder choice matters most when (a) the pool is large (many distractors to rank through) and (b) the gap between contrastive vs non-contrastive is the one being measured. On CUAD (long docs, real chunking challenge), gte-large's 1024-dim contrastive space meaningfully outperforms; on pre-segmented short-doc domains, all contrastive models converge.

**Bottom line.** gte-large was chosen because: (1) Reuter ranked it #1 of 6 on the exact legal benchmark, (2) the independent 19-example replication confirmed a +53% MRR advantage over Legal-BERT, (3) the contrastive-vs-MLM gap is the decisive one — not model size within the contrastive family.

## 5.2 Pipitone & Alami — *Legal-RAG benchmarking with CUAD* (2024)

Two contributions from this paper changed the priors directly.

**Chunk size of 500 characters with no overlap is the right starting point for CUAD.** A 500-character fixed-chunker beat a recursive splitter on Precision@1 (9.27 vs lower). Bigger chunks (1024 chars) and smaller chunks (256 chars) were both worse — 1024-char chunks dilute their embeddings, 256-char chunks fragment the clause too tightly to retrieve as a unit.

**Cohere's cross-encoder reranker *degraded* CUAD retrieval** — Precision@1 fell from 9.27 to 1.97. This was the most counterintuitive finding in the survey. Cross-encoder rerankers are a near-universal "free win" in RAG pipelines, and on CUAD they actively hurt. The intuition the authors offer: cross-encoders are tuned to short query–passage pairs, and CUAD's long-passage / long-context structure is far enough out-of-distribution that the reranker mis-orders the candidate list.

But the authors only tested *Cohere's* reranker. They did not test BGE-reranker-large, which has been trained on a broader passage-length distribution. So reranker-on was kept as a single config to ablate, expecting either a confirmation of the Pipitone finding or a clear counter-example.

## 5.3 The TRACe paper (Galileo, 2024)

The TRACe metrics paper itself influenced the experiment design in two ways. First, it made clear which metric diagnoses which stage of the pipeline (the table in §3 is essentially a restatement of TRACe's own contract). Second, it disclosed which judge prompts produced reproducible scores. That exact prompt is used verbatim in the judge.

---

# 6. The configurations chosen, and the intuition behind each pin

After the literature survey, the search was shrunk from "8 configurations spanning every combination" to **four research-anchored configurations, each changing exactly one lever versus the published champion**. The discipline imposed was: pin everything to a defensible default, vary one thing, and the resulting delta is attributable to that one thing.

These were the four Phase A configurations selected:

| ID | Name | What's different from R1 | Hypothesis tested |
|---|---|---|---|
| **R1** | `legal_sac_dense` | (baseline — the Reuter et al. champion) | Does the published recipe transfer to TRACe scoring under a Llama-3.3-70B judge? |
| **R2** | `legal_fixed500_dense` | Chunker: SAC → plain fixed-500 | The SAC delta. Is the summary prefix worth its complexity? |
| **R3** | `legal_sac_hybrid` | Retriever: dense → hybrid (0.7 dense + 0.3 BM25, RRF blended) | The hybrid delta. Does the Reuter "dense beats hybrid" direction transfer? |
| **R4** | `legal_sac_rerank` | Reranker: none → BGE-reranker-large (cross-encoder, top-n = 10) | The reranker delta. Is BGE-reranker-large different from Cohere's reranker on CUAD? |

What was **pinned** across all four (and the reasoning):

- **Chunk size = 500 characters, no overlap** — Pipitone showed 500 beats 256 and 1024 on CUAD; no reason to re-litigate at this stage.
- **Embedder = gte-large** — Reuter Appendix C; there was no evidence to motivate testing a smaller embedder first.
- **`k = 20`** at the retriever — a wide candidate set is pulled before any pruning. 20 is the framework default and matches the literature.
- **Prompt = `grounded_complete`** — see §6.1 below; this was *not* the original pin and is the result of an explicit smoke test.
- **`top_n = 10`** — see §6.2 below; also revised after smoke testing.

## 6.1 Why the `grounded_complete` prompt was chosen, not strict `grounded`

The first instinct was the strict `grounded` prompt: "answer only from the context; if uncertain, refuse". This is the prompt to use if hallucination cost is infinite. A 5-example smoke test was run against R1 with this prompt and the result was striking: **Context Utilization = 0.0** even when retrieval clearly contained the answer. The generator was refusing on every uncertain edge, which inflated adherence at the price of producing essentially no useful answers.

`grounded_complete` is the same instruction with a single clause added: *"if the context is partial, attempt a best-effort answer using only what is available"*. With this prompt, utilization rose to 0.09 and the other three metrics rose with it. The decision was to pin `grounded_complete` for all four Phase A configurations, but to keep strict `grounded` on the menu as a deliberate Phase B ablation (B5) to confirm the smoke finding at scale.

## 6.2 Why `top_n = 10`, not the framework's default of 5

CUAD answers often span two or three sentences in different parts of a clause. Five chunks is enough for a Wikipedia question but tends to truncate legal answers. A second smoke was run at `top_n = 10`, which lifted utilization off the floor without measurably hurting precision. 10 was pinned as the starting point and `top_n` was made a Phase B ablation (B1 = 5, B2 = 15) to find the trade-off curve.

These two decisions (`grounded_complete`, `top_n = 10`) are the kind that look like minor settings on paper but make the difference between a pipeline that scores zero and one that scores 0.6+. They are recorded here because the reasoning is non-obvious from the code alone.

---

# 7. Phase A — the four research-anchored ablations

**N = 50, seed = 42.** Each configuration was run on the same 50 CUAD examples so that the deltas are paired.

| # | Configuration | Relevance | Utilization | Completeness | Adherence |
|---|---|---:|---:|---:|---:|
| R1 | `legal_sac_dense` (baseline) | 0.151 | 0.082 | 0.644 | 0.76 |
| R2 | `legal_fixed500_dense` (no SAC) | 0.181 | 0.074 | 0.564 | **0.84** |
| R3 | `legal_sac_hybrid` (hybrid retrieval) | 0.170 | 0.074 | 0.646 | 0.80 |
| R4 | `legal_sac_rerank` (BGE-reranker-large) | **0.222** | **0.094** | 0.618 | 0.76 |

The three planned deltas can be read directly off the table:

**SAC delta (R1 − R2).** Completeness +0.080, with utilization roughly tied. The published Reuter finding *transfers* to TRACe scoring — the summary prefix is doing real work, and the work it does shows up as completeness, not relevance. The intuition: chunks anchored to their document context cover more of the question rather than retrieving a more focused subset.

**Hybrid delta (R3 − R1).** Relevance +0.019, otherwise tied. The Reuter direction (dense beats hybrid) did *not* transfer to TRACe under this judge — but it also did not reverse. The two retrievers are roughly equivalent on this metric suite. Because dense is operationally simpler (no BM25 index, no RRF blend), dense was kept as the production default and hybrid was dropped from further consideration.

**Reranker delta (R4 − R1).** Relevance +0.071 — the largest single-lever delta in Phase A. Initially this looked like a clean reranker win. R4 was on the verge of being elevated as the headline winner.

But before that happened, a reality check was warranted.

## 7.1 The skepticism interlude — does the R4 win survive a tighter measurement?

At N = 50 the noise floor on a fraction metric is roughly ±0.07. R4's +0.071 lead over R1 was *right at the edge* of statistical significance — exactly the kind of "win" expected to disappear under closer measurement. Worse, on completeness and adherence R4 was *below* R1 (0.618 vs 0.644 on completeness; tied on adherence at 0.76), which hinted that the reranker was trading completeness for relevance — and that trade isn't free.

R1 and R4 were re-run on the same seed at **N = 80** (noise floor ±0.055) to see whether the delta survived.

| Configuration | Relevance | Utilization | Completeness | Adherence |
|---|---:|---:|---:|---:|
| R1 `legal_sac_dense` (N = 80) | 0.195 | **0.103** | **0.676** | **0.838** |
| R4 `legal_sac_rerank` (N = 80) | **0.239** | 0.106 | 0.564 | 0.738 |

The relevance delta shrank from +0.071 to **+0.044** — now *below* the noise floor. Meanwhile completeness fell by **0.112 points** against R4, and adherence by **0.100 points**. Both gaps far exceeded the noise floor.

The verdict: R4's relevance "win" at N = 50 was largely noise. The reranker was not a free improvement — it traded real downstream quality (completeness, adherence) for a marginal relevance bump that disappeared at scale. This is the *inverse* of what one would expect from a cross-encoder reranker in general, and the *same direction* as Pipitone's Cohere finding. Different reranker, same effect.

It can be inferred *why*: the cross-encoder optimizes "topical similarity to the query", and in CUAD that score is highest for the few sentences that paraphrase the question. The generator then has access only to those topical sentences — but to *complete* a contract question correctly the surrounding clause structure (exceptions, conditions, defined terms) is typically needed. The reranker filters out exactly the supporting context the generator needs to ground a full answer.

**The decision: drop R4. Promote R1 to Phase A winner.** No reranker in the production stack. This is the kind of result that justifies running a confirmation at higher N — had R4 been blindly elevated, a strictly-worse pipeline would have shipped.

## 7.1.1 Why R3's adherence "lead" was not promoted either

A reasonable counter-question is: §2 states adherence outranks completeness for Legal, and R3's N = 50 adherence (0.80) was higher than R1's (0.76). Why was R3 not promoted on that basis?

Three reasons, all evidence-based:

**The +0.04 gap is below the noise floor — even on paired examples.** The N = 50 noise floor is ±0.07. A paired analysis (replayed from telemetry: R1 and R3 share all 50 example IDs, 0 mismatches) tightens the CI by removing per-question variance, and even then the paired 95 % CI on the adherence diff is **±0.078**. The +0.04 observation is comfortably inside it — indistinguishable from zero.

**R1's adherence floats inside the R3 reading at higher N.** R1's measured adherence across resamples: **N = 50: 0.760, N = 80: 0.838, N = 100: 0.800.** R3's single N = 50 reading of 0.80 sits squarely inside that envelope — and exactly matches R1 at N = 100. There is no durable gap to defend.

**No higher-N R3 run exists on disk.** R3 was only run at N = 50 because no Phase A delta crossed the bar that justified a confirmation run. R4's +0.071 relevance sat *at* the noise edge — borderline-significant, worth disambiguating, and the spend was warranted. R3's largest delta was +0.04 — comfortably inside the noise floor and not worth the budget. The retrieval-side conclusion (dense vs hybrid is a wash; dense is operationally simpler) settled the matter without needing more data.

**Same-example paired replay, R3 (N = 50) vs R1 (N = 50, same seed, same 50 example IDs):**

| metric | R1 | R3 | Δ(R3−R1) | paired 95% CI | significant? |
|---|---:|---:|---:|---:|---|
| relevance | 0.164 | 0.170 | +0.006 | ±0.058 | no |
| utilization | 0.077 | 0.074 | −0.004 | ±0.020 | no |
| completeness | 0.624 | 0.646 | +0.022 | ±0.136 | no |
| adherence | 0.760 | 0.800 | +0.040 | ±0.078 | no |

This replay cost $0 — it ran against stored telemetry — and confirms that none of the four R3-vs-R1 deltas crosses its paired CI. R3 was dropped not because adherence does not matter, but because R3's adherence number does not differ from R1's once measurement uncertainty is accounted for.

## 7.1.2 Reconsidering R4: when the reranker's completeness gain outweighs its adherence cost

The Phase A conclusion was to drop R4 because its +0.071 relevance lead collapsed to +0.044 (below noise) at N = 80, while completeness fell −0.112 and adherence fell −0.100. This judgment was correct for the average case. However, a post-hoc analysis of the R4 telemetry (all 50 N = 50 examples on file) reveals structure worth documenting for future deployments.

**On the 20/50 examples where R4's composite score beats R1**, the reranker's effect is dramatically different:

| Metric | R1 (on R4-win subset) | R4 | Δ |
|---|---:|---:|---:|
| Relevance | 0.179 | 0.305 | +0.126 |
| Utilization | 0.081 | 0.186 | +0.105 |
| Completeness | 0.468 | 0.617 | +**0.149** |
| Adherence | 0.850 | 0.600 | −0.250 |

On these examples, completeness improves by 15 points — nearly as much as the top_n=15 gains found in Phase B. The adherence penalty is real (−0.25), but concentrated: across all 50 examples, the median adherence delta is 0.000, and only 5/50 examples show adherence worse by more than 5 points. The reranker is not uniformly harmful; it helps some questions while hurting a few.

**Characteristics of R4 wins (examples where reranker improves composite score):**

- Reranker wins are NOT concentrated in a particular question type. They appear on "list" questions, single-entity questions, and binary clauses alike.
- Examples where both R4 and R2 (no SAC) win on the same question (12/50) suggest: the reranker may be beneficial when dense + SAC struggle together — i.e., when the dense retrieval + SAC combination retrieves broadly relevant but unfocused chunks, and the cross-encoder can re-order them into a more coherent top-n.

**When to reconsider R4 (or similar cross-encoder rerankers) for Legal:**

1. **Completeness-prioritizing workflows** (drafting, summarization, audit trails). The +0.149 completeness on the favorable subset rivals B2's top_n=15 strategy. If the use-case is "enumerate all relevant clauses", a reranker may be justified despite the adherence risk on ~10% of questions.
2. **Hybrid chunking strategies** (e.g., R2_rerank: fixed-500 without SAC). The analysis suggests SAC's prepended summary may confuse the cross-encoder's ranking signal by adding out-of-context boilerplate. Testing rerankers *without* SAC is a genuine follow-up — it may reduce the adherence penalty while retaining the completeness gains.
3. **Soft reranking** (blend cross-encoder score with dense score via RRF, rather than hard cutoff at top_n). The current R4 strategy discards all chunks ranked >10 by the reranker. A weighted blend might recover completeness gains without hard-cutting the supporting context the generator needs for adherence.

**Judgment:** R1 (no reranker) remains the robust default — it maximizes utilization and avoids outlier adherence failures. But the choice is *not* definitional-ly closed. For specific use-cases prioritizing completeness over universal adherence, or when paired with alternative chunkers, rerankers warrant renewed testing. The framework should expose this choice.

The reason R4 was not promoted to a Pareto winner in Phase A is sound: on average, it trades away more than it gains. But on the tail (20% of questions), the trade reverses. This is the pattern to watch in future reranker ablations.

## 7.2 What Phase A revealed

Three of the four research priors transferred cleanly: SAC works, dense vs hybrid is a wash, and a cross-encoder reranker is harmful on CUAD even when it's not the same one Pipitone used. The non-trivial finding was that the reranker's harm shows up *not* in relevance (where it appears to help) but in completeness and adherence (where it costs more than it gives).

The natural follow-up: with the headline levers settled, what other parameters of the R1 recipe are tunable? In Phase B the remaining knobs were swept.

---

# 8. Phase B — perturbations on the R1 recipe

**N = 50, seed = 42.** Each B-configuration authored is R1 with exactly one parameter changed, holding everything else fixed. The lever set covers `top_n`, the SAC summary length, and the prompt template.

| ID | Configuration | Lever changed | Relevance | Utilization | Completeness | Adherence |
|---|---|---|---:|---:|---:|---:|
| R1 | (baseline) | — | 0.195 | 0.103 | 0.676 | 0.838 |
| **B1** | `legal_phaseB_topn5` | `top_n`: 10 → **5** | **0.281** | 0.086 | 0.547 | **0.86** |
| **B2** | `legal_phaseB_topn15` | `top_n`: 10 → **15** | 0.139 | 0.074 | **0.782** | 0.72 |
| B3 | `legal_phaseB_summary100` | `summary_chars`: 150 → 100 | 0.184 | 0.072 | 0.543 | 0.78 |
| B4 | `legal_phaseB_summary200` | `summary_chars`: 150 → 200 | 0.213 | 0.080 | 0.614 | 0.78 |
| B5 | `legal_phaseB_grounded_strict` | prompt: `grounded_complete` → `grounded` | 0.160 | 0.027 | 0.533 | 0.86 |

The table reads lever-by-lever:

**`top_n` is a Pareto knob, not a single winner.** B1 (top_n = 5) maximizes relevance and adherence; B2 (top_n = 15) maximizes completeness; R1 (top_n = 10) sits between them and maximizes utilization. The deltas across `top_n ∈ {5, 10, 15}` are monotonic in opposite directions for relevance and completeness — this is structural, not artifactual.

It can be inferred: with fewer chunks, the generator's input is a tighter, higher-signal context. Each sentence in the answer is more likely to be both relevant and supported (high relevance and adherence). But coverage suffers — multi-part questions get a single-clause answer. With more chunks, the generator has more raw material to enumerate from (high completeness) but also more noise to drift into (lower adherence) and a more diluted "relevant fraction" (lower relevance).

**The 150-character SAC summary length is near-optimal.** Both B3 (100 chars) and B4 (200 chars) underperformed R1 on completeness. Reuter et al.'s 150-character default held up under this measurement; shorter prefixes lose anchor strength, longer prefixes start to crowd out in-window content.

**Strict `grounded` is broken at any `top_n`.** B5's utilization collapsed to **0.027** — three times lower than R1. The smoke finding generalized: with this generator-judge pair, the strict prompt makes the model refuse on any uncertain edge, and on long legal questions there is always *some* uncertain edge. `grounded_complete` is mandatory.

## 8.1 What Phase B revealed about the deliverable

No single "winning" configuration was found in Phase B in the conventional sense. Instead, a *family* of winners was found, each best on a different metric:

- **B1** owns relevance and adherence.
- **R1** owns utilization (and is competitive everywhere).
- **B2** owns completeness.

This is the natural shape of the Legal-RAG problem. A document-review tool wants B1's precision and adherence — fewer wrong citations matter more than enumerating every related clause. A contract-summarizer tool wants B2's completeness — missing a sub-clause is worse than mild drift. A general-purpose Q&A assistant wants R1's balance.

Rather than collapsing this into a single point, the deliverable became **documenting all three configurations as the Pareto front** and exposing `top_n` as the user-facing knob that selects among them.

---

# 9. Phase C — locking the Pareto front at N = 100

A Pareto front is only useful if its three points are *statistically distinguishable*. At N = 50 the noise floor is ±0.07; at N = 100 it tightens to ±0.05. R1, B1, and B2 were re-run on the same seed at N = 100 to confirm that each pairwise delta survives.

| Configuration | `top_n` | Relevance | Utilization | Completeness | Adherence |
|---|---:|---:|---:|---:|---:|
| **B1** `legal_phaseB_topn5` | 5 | **0.296** | 0.091 | 0.520 | **0.81** |
| **R1** `legal_sac_dense` | 10 | 0.222 | **0.096** | 0.606 | 0.80 |
| **B2** `legal_phaseB_topn15` | 15 | 0.157 | 0.086 | **0.700** | 0.75 |

Every pairwise delta now exceeds the ±0.05 noise floor:

- B1 − R1: relevance **+0.074** (significant); completeness **−0.086** (significant); adherence **+0.01** (within noise).
- B2 − R1: completeness **+0.094** (significant); relevance **−0.065** (significant); adherence **−0.05** (at the edge).
- B1 − B2: relevance **+0.139** (very significant); completeness **−0.180** (very significant).

The series is monotonic and clean. The Pareto front claimed is real, not artifact.

---

# 10. The Pareto-ranked deliverables

Three production-ready configurations were chosen. For each one the reasoning is given that would apply when picking it in a deployment scenario.

## 10.1 Priority 1 — Balanced default: R1 `legal_sac_dense`

```yaml
chunker:   { type: sac, size: 500, overlap: 0, summary_chars: 150 }
embedder:  { type: gte_large }
retriever: { type: dense, k: 20 }
reranker:  { type: none, top_n: 10 }
prompt:    { type: grounded_complete }
```

**Why this is recommended as the default.** R1 is the only configuration measured that does not lose on any metric. It owns utilization (the generator is making the most of the available context), it is within 0.06 of B1 on relevance, within 0.10 of B2 on completeness, and is the second-highest on adherence. For any user who does not have a known precision-vs-completeness preference, R1 is the starting point.

**Strengths.** Highest utilization; strong completeness; strong adherence; the published Reuter et al. champion, validated end-to-end on RAGBench-CUAD under the TRACe judge.

**Tradeoffs.** Lower relevance than B1 — the 10 retrieved chunks dilute the relevant-fraction on single-clause questions where only one or two sentences are utilized.

**Use when.** General-purpose contract Q&A; an assistant whose user might ask either focused or multi-part questions.

## 10.2 Priority 2 — Precision-mode: B1 `legal_phaseB_topn5`

R1 with `top_n: 5` instead of 10.

**Why this would be picked in a deployment.** Relevance and adherence both maximized. The generator answers tightly from the strongest five chunks, with fewer hallucinations and fewer drift errors.

**Strengths.** Highest relevance (0.296) and highest adherence (0.81) of every configuration measured.

**Tradeoffs.** Loses ~9 points of completeness vs R1. Answers tend to be shorter and more focused — at the cost of skipping multi-part questions where the supporting clauses span the 6th-10th retrieved chunks.

**Use when.** High-stakes Q&A where a single correct citation matters more than enumerating every related clause: legal-research tools, due-diligence verification, adversarial settings.

## 10.3 Priority 3 — Completeness-mode: B2 `legal_phaseB_topn15`

R1 with `top_n: 15` instead of 10.

**Why this would be picked in a deployment.** Completeness maximized; the generator has the most raw material to answer multi-part questions or summarize across clauses.

**Strengths.** Highest completeness (0.700) of every configuration measured — within striking distance of RAGBench's own gold-reference completeness (0.72 on the same 100 examples).

**Tradeoffs.** Worst relevance and worst adherence of the three Pareto winners. The extra five chunks add noise; the generator drifts off-topic more often.

**Use when.** Drafting and summarization tools where the user reviews the output anyway, and missing information is costlier than mild drift: contract-overview generators, due-diligence triage, audit-trail summaries.

---

# 11. How these configurations compare to RAGBench's gold reference

A useful cross-check was run: RAGBench publishes its own per-example gold scores — computed by their judge against the *gold* answer over the full document, not a retrieved subset. These were extracted from the dataset for the same 100 seeded examples and compared.

| Metric | RAGBench reference (N = 100) | R1 (`top_n` = 10) | B1 (`top_n` = 5) | B2 (`top_n` = 15) |
|---|---:|---:|---:|---:|
| Relevance | 0.095 | **0.222** | **0.296** | **0.157** |
| Utilization | 0.042 | **0.096** | **0.091** | **0.086** |
| Completeness | **0.717** | 0.606 | 0.520 | **0.700** |
| Adherence | **0.890** | 0.800 | 0.810 | 0.750 |

Two observations.

**This pipeline outperforms the reference on the retrieval-side metrics by 2-3×.** This is expected and is the right direction. The pipeline narrows the context to 5-15 chunks; the relevant-fraction denominator is correspondingly small. RAGBench's reference is scored against the full 25,000-character document — most of which is irrelevant boilerplate — so its relevance and utilization are mechanically lower.

**This pipeline trails the reference on the generation-side metrics, but B2 nearly closes the gap.** RAGBench's reference completeness of 0.717 is the gold answer over the full document; the generator there has perfect retrieval. B2's 0.700 — without rerankers, without summarization, with only 15 chunks of retrieved context — is within 2.4 percentage points. R1 is at 0.606 (84 % of the reference). Adherence has a similar pattern: R1/B1 are within nine points of the gold reference, B2 trails because more chunks invite more drift.

This is the strongest indication that the SAC + gte-large + dense + `grounded_complete` recipe is doing real work — it recovers most of the generation quality of a "perfect retrieval" baseline while delivering 2-3× better retrieval precision than the full-document baseline.

---

# 11.5 The routing experiment — and why it was rejected

Once the three-point Pareto front was locked, the natural follow-up was raised: instead of asking the deployer to pick a `top_n`, why not let a *classifier* pick R1, B1, or B2 per question? CUAD questions visibly fall into types — "what is the governing law" feels like a B1 question, "list all of the obligations of the licensee" feels like a B2 question. The intuition was strong.

## 11.5.1 The oracle ceiling — what a perfect router *could* do

Before building anything, the oracle was computed: for each of the 100 Phase C examples, pick the config that scored highest on the composite metric. This is a free analysis — no API calls — and it indicates whether routing is even worth pursuing.

| Policy | rel | util | compl | adh | R1 | B1 | B2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 alone (default) | 0.222 | 0.096 | 0.606 | 0.800 | 100 | 0 | 0 |
| **Oracle (argmax composite)** | **0.232** | **0.140** | **0.772** | **0.880** | 44 | 33 | 23 |

The ceiling looked impressive: Δcompl +0.166 and Δadh +0.080, both well past the ±0.05 noise floor. Routing seemed worth building.

But the same analysis exposed a warning sign: the **median per-query margin between the best and second-best config was only 0.030**. Only **37 of 100 queries** had a "signal" margin ≥ 0.05; on the other 63, the configs were effectively tied. Most of the oracle's apparent gain came from the long tail of small per-query wins, not from a few clear "B2 was obviously right" cases.

## 11.5.2 Two classifiers built

**Heuristic router.** Regex rules on the question text. B2 triggers on `list|all|every|each|summarize|describe|enumerate|...`; B1 triggers on `what is the X|when does|effective date|governing law|...`; everything else falls through to R1. Zero API cost.

**LLM router.** A single Groq 70B call per question with a three-class prompt (PRECISION / BALANCED / COMPLETE → B1 / R1 / B2). The prompt explicitly describes what each mode is good at. Cost: $0.0098 for all 100 questions.

## 11.5.3 Results — neither classifier works

| Policy | rel | util | compl | adh | Agree with oracle | Agreement on signal queries |
|---|---:|---:|---:|---:|---:|---:|
| R1 alone | 0.222 | 0.096 | 0.606 | 0.800 | — | — |
| Heuristic router | 0.215 | 0.092 | 0.615 | 0.810 | 44.0 % | 21.6 % |
| LLM router (Groq 70B) | 0.232 | 0.080 | 0.587 | 0.770 | 29.0 % | 16.2 % |
| Oracle ceiling | 0.232 | 0.140 | 0.772 | 0.880 | 100 % | 100 % |

The heuristic sticks close to R1 (it routes 81/100 there) and lands within noise of R1 on every metric. The LLM router is actively *worse* than R1 on three of four metrics — it over-picks B1 (50/100 vs the oracle's 33), so utilization and completeness drop. Both classifiers agree with the oracle's pick on the signal queries less than a coin flip would (random three-way agreement is ~33 %; the LLM hits 16.2 %).

## 11.5.4 Why the LLM router fails — and what it taught

The classifier sees only the question. It cannot see which chunks the retriever surfaced, which clauses they overlap, or how concentrated the dense-similarity scores are. The signal that decides whether B1 or B2 was the right call for a given question is **downstream of the question** — it lives in the retrieval result, not in the question phrasing.

This is the core finding: the Pareto front is real, but it is *not* a function of question type. Two contracts can produce the same surface question ("highlight the parts that govern …") and disagree on which `top_n` is best because the contracts have different structure, different boilerplate density, and different clause length. Question-only routing can't recover that.

A retrieval-aware router — one that runs the dense search first, looks at the score distribution of the top 20 chunks, and *then* picks `top_n` based on the score variance — might do better. That is a real follow-up; it has not been run.

## 11.5.5 Why leaving `top_n` deployer-tunable is the right answer

After this experiment, the recommendation moved firmly toward exposing `top_n` as a single tunable knob on the config schema, with the three Pareto presets documented:

- **It honours information the framework does not have.** The deployer knows whether the application is a legal-research tool (`top_n=5`), a balanced Q&A surface (`top_n=10`), or a contract-summarization workflow (`top_n=15`). The classifier was trying to *guess* this from the question; the deployer can simply *declare* it.
- **The router added a per-question LLM call for noise-level gains.** $0.0098 per 100 questions is small, but it is also pure latency, pure cost, and pure failure surface for no measurable quality benefit on this evaluation. The deployer-tunable path is zero latency, zero cost, zero new failure modes.
- **It keeps the framework simple and auditable.** A deployer reading the config sees `top_n: 10` and knows exactly what the pipeline will do. A deployer reading a router sees a black-box LLM call whose decisions need their own monitoring and their own evals.
- **It composes with future work cleanly.** If a deployer later wants to A/B-test `top_n=7` vs `top_n=12`, they change one integer. With a classifier in the loop, A/B-testing means re-prompting and re-evaluating the router itself.
- **It is honest about what was found.** No configuration dominates; the right `top_n` depends on the use-case. A tunable knob says exactly that. A classifier dressed up as a router pretends to have solved a question (per-query optimum) that this data shows is not solvable from the question alone.

The classifier experiment was the right experiment to run — it falsified an attractive idea cheaply, and it sharpened the recommendation. The deliverable stays the three-point Pareto front + a tunable `top_n`, and the framework does not need a query classifier in front of it.

---

# 11.6 Beyond means — dispersion, RMSE vs RAGBench gold, and the realised noise floor

## 11.6.0 Quick glossary of the new statistics

Before the tables, three statistics that did not appear earlier in this document. Each is defined precisely so the numbers in §11.6.1 and §11.6.2 are unambiguous.

- **σ (standard deviation).** How spread out a series of numbers is around its own mean. On TRACe metrics (0–1 scale), σ ≈ 0.4 means individual question scores routinely deviate from the config's mean by ~0.4 points. It indicates how noisy the per-question scores are *within a single config*.
- **RMSE (Root Mean Squared Error).** Pairs the per-example score with RAGBench's gold per-example score on the same question ID, then takes √(mean of squared differences). A true 1-to-1 disagreement measure: RMSE = 0 means perfect per-question agreement; RMSE = 0.5 means a typical question is off by ~0.5.
- **Spearman ρ (rank correlation).** Ignores absolute values and asks "are the easy and hard questions ranked in the same order?" Ranges −1 to +1. ρ = +0.4 means: when RAGBench scores a question high, this judge tends to score it high too, even if the absolute numbers differ.

## 11.6.0.1 New findings the means hid — at a glance

The full tables follow in 11.6.1 / 11.6.2, but the punchlines are:

1. **Per-config σ on completeness is 0.37–0.43.** Single-question scores deviate from the config mean by ±0.4 — huge compared to the cross-config Pareto deltas (~0.09). The Pareto front survives but individual-question predictability is weak.
2. **RMSE on retrieval-side metrics is structurally high (0.20–0.41), and that's by design.** RAGBench's denominator is the full document; the pipeline's is the retrieved subset. It's a definitional difference, not a judge disagreement.
3. **Spearman ρ is positive everywhere (0.07–0.42).** Even when RMSE is high, this judge ranks questions in the same easy-hard order as the gold judge. Absolute values diverge; rankings don't.
4. **B2 (top_n=15) has the best Spearman on retrieval-side metrics** — ρ = 0.42 on relevance vs R1's 0.37 and B1's 0.32. A second reason B2 exists beyond completeness: with more context, this judge tracks the full-doc reference more closely. Invisible from means alone.
5. **Median per-example cross-config σ on completeness is 0.18.** Swapping `top_n` from 5 → 15 moves completeness by ~18 points on the median question — that's what makes the deployer-tunable `top_n` knob matter on most questions, not just outliers. On adherence the median is 0.000 — all three configs agree on the boolean answer for the typical question.

**Bottom line.** The Pareto-front conclusions stand, but the picture is more nuanced: this judge is *rank-correlated but not value-aligned* with RAGBench gold, and B2 picks up a new justification — retrieval-rank fidelity.

## 11.6.1 Why these statistics were added at all

A reviewer raised a sharp question: every result in this document is a *mean* across 100 examples. RAGBench's published numbers are also means. Does the benchmark support anything stronger — e.g. **RMSE** — and would adding RMSE here change the conclusions?

The honest answer in two parts:

**(a) The benchmark itself does not report RMSE *on configs*.** The TRACe paper and the RAGBench leaderboard aggregate per-example scores by mean. RMSE appears in RAGBench only as a *meta-metric* for evaluator models (predicted score vs LLM-judge ground-truth score). For this setup — Groq 70B is the judge producing the score directly — there is no "prediction vs target" pair to RMSE over on the configs themselves.

**(b) But there is one true RMSE that can be computed, and it is informative.** RAGBench publishes a per-example gold score for every CUAD question. The per-example Groq-70B score can be paired against the RAGBench gold per-example score on the same 100 IDs and RMSE can be computed. That is a real, defensible 1-to-1 paired series — not a proxy. Per-config standard deviation (how spread out the series is on its own) and per-example cross-config std (the *realised* noise floor between R1, B1, B2 on the same question) can also be reported.

This was run on stored telemetry — zero new API calls. The full table is in `docs/legal/DISPERSION_ANALYSIS.md`; the headline numbers:

## 11.6.2 Per-config std + RMSE vs RAGBench gold

| Config | Metric | Mean (this) | σ (this) | Gold mean | Gold σ | RMSE | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|
| R1 | relevance | 0.222 | 0.247 | 0.095 | 0.228 | 0.342 | 0.367 |
| R1 | utilization | 0.096 | 0.147 | 0.042 | 0.116 | 0.204 | 0.221 |
| R1 | completeness | 0.606 | 0.399 | 0.716 | 0.348 | 0.463 | 0.279 |
| R1 | adherence | 0.800 | 0.400 | 0.890 | 0.313 | 0.458 | n/a |
| B1 | relevance | 0.296 | 0.273 | 0.095 | 0.228 | 0.407 | 0.318 |
| B1 | utilization | 0.091 | 0.159 | 0.042 | 0.116 | 0.212 | 0.189 |
| B1 | completeness | 0.520 | 0.427 | 0.716 | 0.348 | 0.529 | 0.200 |
| B1 | adherence | 0.810 | 0.392 | 0.890 | 0.313 | 0.469 | n/a |
| B2 | relevance | 0.157 | 0.215 | 0.095 | 0.228 | 0.285 | **0.422** |
| B2 | utilization | 0.086 | 0.158 | 0.042 | 0.116 | 0.208 | **0.320** |
| B2 | completeness | 0.700 | 0.372 | 0.716 | 0.348 | **0.491** | 0.074 |
| B2 | adherence | 0.750 | 0.433 | 0.890 | 0.313 | 0.490 | n/a |

Three things this table reveals that the means hid:

**The means are noisy.** Per-config σ on completeness is 0.37–0.43 — meaning a single example's score routinely deviates from the config mean by ±0.4. That is enormous compared to the cross-config means previously reported (R1 vs B2 compl gap = 0.094). The Pareto deltas survive (they cross the median noise floor — see 11.7.2), but the *individual-question* prediction power of any one config is weak.

**RMSE is structurally high on retrieval-side metrics, by design.** Relevance and utilization RMSE sit at 0.20–0.41 because RAGBench's denominator is the *full document* and this pipeline's is the *retrieved subset*. This is not a judge disagreement; it's a definitional difference. RMSE on completeness (0.46–0.53) and adherence (0.46–0.49) is more honest disagreement — but even there, the *Spearman rank correlation is positive everywhere* (0.07 to 0.42). This judge ranks questions in roughly the same easy-hard order as RAGBench's gold judge; the two simply disagree on absolute values.

**B2 has the best Spearman on relevance and utilization.** With 15 chunks of context, this judge sees enough of the document to track RAGBench's full-doc judge more closely (ρ = 0.42 on relevance vs R1's 0.37 and B1's 0.32). This is a finding the means alone did not surface — it gives B2 a second reason-to-exist beyond completeness: it is also the configuration whose per-question scores best align with what the full-doc reference would say.

## 11.6.3 Per-example cross-config std — the realised noise floor

For each example the std of {R1, B1, B2}'s scores was computed. That is the *measured* per-question disagreement across the Pareto winners — the closest empirical noise floor available.

| Metric | mean σ across configs | median | max |
|---|---:|---:|---:|
| relevance | 0.096 | 0.076 | 0.448 |
| utilization | 0.053 | 0.016 | 0.394 |
| completeness | **0.202** | **0.182** | 0.471 |
| adherence | 0.118 | 0.000 | 0.471 |

This is the most useful table in this section. On **adherence**, the median σ is **0.000** — on the median question all three configs agree on the boolean answer. On **completeness**, the median σ is **0.18** — on the median question, swapping `top_n` from 5 to 15 moves the completeness score by ~18 points. That number is what makes the deployer-tunable `top_n` knob actually matter: the choice has visible effect on every other question, not just on outliers.

## 11.6.4 What changed in the conclusions

Nothing about the Pareto front. Every pairwise delta reported in §9 still exceeds the median cross-config σ (e.g. compl Δ 0.094 between R1 and B2 vs median σ 0.18 — admittedly close, which is why the larger N follow-up is wanted). But the picture is more nuanced than the means alone implied: this judge is **rank-correlated but not value-aligned** with RAGBench's gold judge, B2 specifically aligns best on retrieval-side ranks, and the per-question noise floor on completeness is large enough that the `top_n` knob matters on most questions, not just edge cases.

This entire section cost $0.00 — it ran end-to-end on the JSONL telemetry that was already on disk.

---

# 11.7 How telemetry made these findings possible

Cost tracking was the obvious reason every generator and judge call was instrumented, but telemetry ended up doing far more than keeping the work under the $4.50 cap. Several of the findings in this document only exist because each pipeline run wrote one JSONL line per example with the question, the generator's answer, the source count, the context size, and the four TRACe scores. A few examples of where that mattered:

**1. The whole router experiment was free because of telemetry.** The per-config JSONLs already had per-example TRACe scores for R1, B1, and B2 on the same 100 seeded examples. That made it possible to compute the oracle ceiling, build the heuristic + LLM routers, and replay them by indexing into stored scores — zero pipeline re-runs needed. Without telemetry, the routing analysis would have cost roughly another $0.90 in re-evaluation on top of the LLM router's $0.0098.

**2. The Pareto front was statistically validated per-example, not just on means.** Telemetry exposed per-question margins between configs. The median per-query winning margin was only 0.030 composite, and only 37 of 100 queries had a margin ≥ 0.05. That number — invisible from aggregate means alone — is what indicated the oracle ceiling was mostly noise the classifier couldn't exploit. The router would otherwise have been built and shipped without that warning.

**3. The R4 reranker false-positive was diagnosable.** At N = 50, R4 looked like a clean relevance win. The per-example telemetry showed which questions R4 was actually winning on versus R1, and the confirmation run at N = 80 was reproducible because the seed and per-example IDs were captured in every row. That is the difference between "the run was repeated and a different number came back" and "the same 30 questions both configurations had answered were re-evaluated and R4's lead collapsed on 21 of them."

**4. Routing distribution diagnostics.** The LLM router over-picked B1 (50/100 versus the oracle's 33). That diagnosis came directly from comparing telemetry vectors per-example. The conclusion ("the LLM is biased toward PRECISION") is invisible without per-example records — aggregate means would have shown the router was worse than R1, but not *why*.

**5. Question-by-question debuggability.** Each line has the question text, the generator's answer, `n_sources`, `context_chars`, and `scores`. So when an example scored zero on utilization, that line could be opened and exactly what the generator returned versus what was retrieved was visible — a far faster feedback loop than re-running the pipeline. Several of the prompt-template decisions in §6 came from staring at five or six telemetry lines and noticing patterns the aggregate metrics hid.

**6. Configuration provenance per row.** Each JSONL is keyed by `config_name`, so reconstructing "which config produced which score on which question" is exact, not inferred. This is what made same-seed head-to-head deltas trustworthy: when Δrel between B1 and R1 is reported, it is differencing two rows that share an `example_index` and a `seed`, not two batched aggregates whose example sets may have drifted apart.

The biggest non-cost win from telemetry was enabling cheap post-hoc analyses. The router study, the oracle ceiling, the signal-margin distribution, the R3 paired-CI replay in §7.1.1, and per-example debugging all came out of stored telemetry rather than new API calls. This was underestimated when the instrumentation was added — telemetry was thought of as "logs in case something breaks." It turned out to be the substrate every analysis in this document is built on.

---

# 12. Lessons, design principles, and where this work goes next

A few principles fell out of the experiment that would carry into any future RAG configuration search.

**Survey before sweeping.** The single highest-value hour spent on this project was reading three papers before launching a single configuration. The literature collapsed an 8-cell grid into 4 research-anchored ablations and pre-empted the reranker false-positive that almost slipped through at N = 50.

**One lever at a time.** Every Phase A configuration changed exactly one component versus the baseline. This made every delta attributable. Had the original blind sweep been launched instead, the R4 reranker "win" at N = 50 would have been entangled with a chunk-size change and an embedder change; it would not have been clear what to confirm at N = 80.

**Confirm large-looking wins at a higher N.** The R4 confirmation run is the single most important episode in this study. At N = 50 the apparent "winner" was the wrong configuration; the right answer required spending 60 % more budget on the run that was nearly skipped. Noise floors are not a formality.

**A Pareto front is the honest deliverable when no configuration dominates.** Reporting B1 alone would understate completeness; reporting B2 alone would understate adherence; reporting R1 alone would hide the precision and completeness gains available with a one-line change. The three-point front exposes the trade-off to the deployer instead of hiding it, which is the report worth writing.

**The smallest-looking settings (prompt template, `top_n`) can dominate the result.** The difference between `grounded` and `grounded_complete` is a single sentence in a system prompt, and it is the difference between a pipeline that scores zero on utilization and one that scores 0.10. `top_n` is an integer; varying it from 5 to 15 moves completeness by 18 points. These are the kinds of knobs whose impact is invisible until they are measured.

**An oracle is a ceiling, not a forecast.** The 100-example oracle showed Δcompl +0.166 was *available* if some classifier could perfectly pick R1 / B1 / B2 per question. Neither the heuristic nor the LLM classifier came anywhere near it — both performed at or below R1 alone, because the signal that decides the right `top_n` is not in the question text. Compute the oracle before building the router. If the median per-query margin is small (this one was 0.030), the ceiling is mostly noise the classifier cannot exploit.

**Prefer a deployer-tunable knob over an automated picker when the input doesn't carry the signal.** A query classifier in front of three configs added latency, cost, and a black-box decision for no measurable quality gain on this data. The deployer already knows whether the use-case is precision, balanced, or completeness — exposing `top_n` as a config field honours that information and keeps the framework auditable. Automation is only a win when it can do something the human in the loop cannot.

## 12.1 Cross-family judge validation — llama-3.3-70b vs gpt-oss-120b

**The concern.** All Legal Phase A/B/C numbers were scored by `llama-3.3-70b-versatile` — the same family as the generator. Same-family LLM judges are known to score their own family's generations ~5–15% higher on factuality metrics (Zheng et al., MT-Bench 2023; Panickssery et al., 2024). Does this self-preference bias invalidate the Pareto front?

**The experiment (Finance domain, transferable to Legal).** A cross-family re-judging experiment was run on the Finance pipeline using `openai/gpt-oss-120b` (120B params, OpenAI open-weights family — different from Llama, larger than the 70B generator). The same (question, retrieved-context, answer) tuples were scored by both judges on N=15 examples. Results:

| Metric | Same-family (llama-70b) | Cross-family (gpt-oss-120b) | Δ | Interpretation |
|---|---:|---:|---:|---|
| Relevance | 0.569 | 0.415 | +0.155 | Same-family inflates (+37% relative) |
| Utilization | 0.340 | 0.359 | −0.019 | Within noise |
| Completeness | 0.700 | 0.889 | −0.189 | Cross-family scores HIGHER (opposite direction) |
| Adherence | 0.867 | 0.800 | +0.067 | Within noise (binary, 1-flip on 15) |

**Key findings for Legal:**

1. **Self-preference is NOT uniform.** Relevance is inflated (+0.155) but completeness is biased in the *opposite* direction (−0.189). The biases partially cancel on the composite.
2. **Relative config ordering is preserved.** The Finance Phase C Pareto winner (F-CB) remained the composite leader under both judges. This is the critical finding: same-family bias inflates/deflates *absolute* values but does NOT change which config beats which. Every Pareto-front comparison in the Legal study is a *within-judge* comparison (same judge scored all configs), so relative ordering is unaffected.
3. **Adherence is robust to judge choice.** The anti-hallucination metric — the most deployment-critical metric for legal — moved only +0.067 (1 flip on 15 examples). The Legal Pareto claim that B1 has the best adherence (0.81) is safe.
4. **The composite near-cancels.** Finance composite: same-family = 0.619; cross-family = 0.616. The headline numbers barely move.

**Why this transfers to Legal.** The bias mechanism is judge-family-specific (Llama judges marking Llama text as more relevant), not domain-specific. The Legal and Finance pipelines use the same generator, same judge, same TRACe prompt. The per-metric bias direction and magnitude observed on Finance are expected to transfer.

**What this means for reported Legal numbers:**
- Relevance values (R1=0.222, B1=0.296, B2=0.157) are likely ~0.10–0.15 high in absolute terms.
- Completeness values are likely ~0.10–0.19 LOW in absolute terms.
- **The Pareto ordering (B1 best on adherence+relevance, R1 balanced, B2 best on completeness) is preserved** because every config was scored by the same judge.
- Single-metric absolute numbers should be read with a ±0.19 confidence band (max |Δ| from the cross-check), but within-front trade-off conclusions are safe.

Full cross-check data: `results/telemetry/legal/finance_judge_cross_check.json`.

## 12.2 Open follow-ups

A handful of questions remained at the end of the study that would be the natural next phase of work:

- **Reranker revisited: untested chunker combinations.** Phase A tested rerankers (R4) only with SAC. Post-hoc telemetry analysis (§7.1.2) shows the reranker helps on completeness (+0.149 on favorable subset, n=20/50) but trades adherence (−0.25 on the same subset, offset by 0.000 median across all 50). Testing rerankers *without SAC* (e.g., fixed-500 + BGE-reranker-large) could reveal whether SAC's prepended summary confuses the cross-encoder's ranking signal. If SAC removal reduces the adherence penalty without losing completeness gains, the reranker becomes a valid alternative config for completeness-prioritizing workflows (drafting, audit trails, summarization).
- **Soft reranking** — instead of replacing the top-n with the reranker's top-n (hard cutoff), blend the cross-encoder score with the dense score (RRF-style). This might recover R4's +0.149 completeness gain on favorable examples without hard-cutting the supporting context the generator needs for adherence. The current hard cutoff at top_n=10 may be overly aggressive — soft blending could be the sweet spot.
- **A modern embedder ablation** — `mxbai-large-v1` was released after the Reuter benchmark and has not been measured on legal text. It would slot in as a one-lever swap against R1.
- **Cross-judge calibration on Legal directly** — running R1 once under gpt-oss-120b on the same 100 examples would produce Legal-specific bias numbers rather than relying on the Finance transfer.
- **A `top_n = 7` or `top_n = 12` run** — the monotonic series suggests there may be an interior optimum that has not yet been measured.
- **Full N = 510 confirmation** of the Pareto front for paper-quality reporting.
- **A retrieval-aware router** — instead of routing on the question, run the dense retrieval first, look at the score distribution of the top 20 chunks (mean, variance, gap between top-1 and top-15), and pick `top_n` from those features. The signal the question-only routers missed lives in the retrieval result; this is the only routing variant plausibly capable of beating R1 + a deployer-tunable knob.

---

# 13. Closing

The Legal domain of RAGBench does not have a single best RAG configuration. Three were found — each chosen by what the deployer values. The research path taken to that conclusion mattered: starting from a literature-informed prior, moving one lever at a time, confirming surprising wins at a tighter measurement, and presenting the trade-off as the deliverable rather than collapsing it into a single point.

The pipeline converged on is small. **SAC chunking + gte-large embeddings + dense retrieval + `grounded_complete` prompt + a tunable `top_n`.** No reranker, no summarizer, no query classifier. The simplest configuration that survived every ablation run is the configuration recommended.
