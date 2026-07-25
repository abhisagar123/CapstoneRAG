# Low-Level Design (LLD) — CapstoneRAG

**Companion to:** [`HLD.md`](./HLD.md) (system-level *what/why*). This document is the *how*.
**Status:** living document · last updated 2026-07-11.

> ⚠️ **Design intent vs as-built.** Sections marked **AS-BUILT** reflect real, shipped code (verified
> against the source). Unmarked sketches (e.g. the optional QueryTransform/Summarizer, the `expand_grid`
> generator, Drive persistence) are *planned* shape and may change. When a sketch and the code disagree,
> the code wins — file an update here.

---

## 1. Module map

```
src/
├── data_loader.py        # load_domain(); domain → config map; sampling
├── chunking/             # one file per strategy (CONVENTION for multi-impl components)
│   ├── base.py           #   Chunk dataclass + Chunker interface + helpers
│   ├── fixed_chunker.py  #   FixedChunker (baseline)  [type "fixed"]
│   ├── noop_chunker.py   #   NoOpChunker (no-chunking) [type "none"]
│   └── __init__.py       #   re-exports + imports each strategy so it registers
├── embeddings/           # Embedder interface + one file per model impl
│   ├── base.py           #   Embedder interface
│   ├── sentence_transformer_embedder.py  # any sentence-transformers model [types "sentence_transformer"/"minilm"]
│   └── __init__.py       #   load_embedders() lazily registers (keeps torch out of `import src`)
├── indexing/             # ✅ Index backends (package, per convention)
│   ├── base.py           #   Index interface + RetrievedChunk result type
│   ├── faiss_index.py    #   FaissIndex (exact IP); per-example | pooled mode [type "faiss"]
│   └── __init__.py       #   re-exports + registers (faiss imported lazily → light)
├── retrieval/            # ✅ Retriever strategies (package, per convention)
│   ├── base.py           #   Retriever interface
│   ├── dense_retriever.py #  DenseRetriever (text→nearest chunks) [type "dense"]
│   └── __init__.py       #   re-exports + registers; sparse/hybrid = sibling files later
├── reranking/            # ✅ Reranker strategies (package)
│   ├── base.py           #   Reranker interface
│   ├── noop_reranker.py  #   NoOpReranker [type "none"] — light control arm
│   ├── cross_encoder_reranker.py  # CrossEncoderReranker [type "cross_encoder"] — heavy (torch)
│   └── __init__.py       #   registers noop on import; load_rerankers() for the cross-encoder
├── repacking/            # ✅ Repacker strategies (package, one file per strategy)
│   ├── base.py           #   Repacker interface
│   ├── forward_repacker.py #  ForwardRepacker [type "forward"]
│   ├── reverse_repacker.py #  ReverseRepacker [type "reverse"]
│   ├── sides_repacker.py  #  SidesRepacker   [type "sides"]
│   └── __init__.py       #   re-exports + registers (pure Python, light)
├── prompting/            # ✅ PromptBuilder strategies (package)
│   ├── base.py           #   PromptBuilder interface + format_chunks() helper
│   ├── grounded_prompt_builder.py  # GroundedPromptBuilder [type "grounded"] — baseline
│   ├── minimal_prompt_builder.py   # MinimalPromptBuilder  [type "minimal"]  — contrast arm
│   ├── grounded_complete_prompt_builder.py  # [type "grounded_complete"] — grounding + completeness steer
│   └── __init__.py       #   re-exports + registers (pure Python, light)
├── generation/           # ✅ Generator strategies (package)
│   ├── base.py           #   Generator interface
│   ├── echo_generator.py #   EchoGenerator [type "echo"] — light, no model (tests/wiring)
│   ├── ollama_generator.py #  OllamaGenerator [type "ollama"] — local Ollama HTTP (default)
│   ├── hf_generator.py   #   HuggingFaceGenerator [type "hf"] — in-process transformers, COLAB
│   └── __init__.py       #   registers echo on import; load_generators() for ollama/hf
├── segmentation/         # ✅ pipeline→evaluator bridge (package)
│   ├── base.py           #   SentenceSplitter interface + OutputSegmenter (RAGBench keyer)
│   ├── regex_splitter.py #   RegexSplitter [type "regex"] — baseline, no deps
│   ├── nltk_splitter.py  #   NltkSplitter  [type "nltk"]  — punkt; via load_nltk_splitter()
│   └── __init__.py       #   registers regex on import; load_nltk_splitter() for nltk
├── query.py              # (optional) QueryTransform: HyDE / decomposition
├── summarizer.py         # (optional) Summarizer: context compression
├── registry.py           # ✅ type-string → class registry + @register decorator + build()
├── config.py             # ✅ StageConfig/PipelineConfig + load_config(yaml) + validate
│                         #    (schema lives here, in one file; grid generator deferred)
├── pipeline.py           # ✅ Pipeline: build_pipeline(cfg) assembles; index_documents() + answer()
├── runner.py             # ✅ ExperimentRunner: run_matrix() loops configs×domains → resumable CSV
├── judge/                # ✅ TRACe judge — produces R/U labels (the evaluator's hard half)
│   ├── base.py           #   Judge interface + EXACT Appendix-7.4 prompt + JSON parse + scores_from_label adapter
│   ├── fake_judge.py     #   FakeJudge [type "fake"] — deterministic, no model (tests/wiring)
│   ├── ollama_judge.py   #   OllamaJudge [type "ollama"] — local Ollama HTTP (default; llama3.1:8b)
│   ├── hf_judge.py       #   HuggingFaceJudge [type "hf"] — in-process transformers, COLAB
│   └── __init__.py       #   registers fake on import; load_judges() for ollama/hf
└── evaluator/
    ├── trace.py          # ✅ 4 TRACe metrics from labels (BUILT)
    ├── validate.py       # ✅ validate the MATH half vs reference scores (BUILT)
    ├── judge_validate.py # ✅ validate the JUDGE half vs reference scores (§9.4)
    └── compare.py        # ✅ our matrix scores vs reference scores (gaps + bar charts)

(RGB — Task 2 — lives OUTSIDE evaluator/, at the repo top level, since it is a whole benchmark
 harness rather than a pure-metric file; see §10:)
src/rgb.py                # ✅ RGB pure core: prompt + doc-mixing + matching + metrics (Phase 3)
scripts/run_rgb_eval.py   # ✅ RGB runner (I/O + loop over the core)
tests/check_rgb.py        # ✅ RGB offline checks (19)
```

> **Convention — one file per strategy for multi-implementation components.** Any component expected to
> grow several swappable strategies (chunker, embedder, index, retriever, reranker) is a *package* **from the
> start — even when only one implementation exists yet** (don't defer it to "when the 2nd strategy lands"): a
> `base.py` holding the shared interface + data structures, one file per concrete strategy, and an `__init__.py`
> that re-exports the contract and imports each strategy file so its `@register` decorator runs. Every such
> component MUST define its interface in `base.py` (e.g. `Index`, `Retriever`) — an implementation without a
> declared interface is a convention violation. Benefits:
> teammates add a strategy by dropping in a new file + one import line (no merge conflicts on a shared file),
> and each strategy is self-contained and readable. **File naming:** descriptive snake_case carrying the
> component noun — `fixed_chunker.py`, `noop_chunker.py`, later `pgc_chunker.py` (PEP 8: modules lowercase;
> NOT `FixedChunker.py`). Single-implementation components (e.g. `data_loader.py`, `repacker.py`) stay flat
> files until they need to grow. ⚠️ The `__init__.py` imports are **required** — a
> strategy whose file is never imported never registers (decorators only run on import).

## 2. Core data structures

```python
@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str            # which source document
    chunk_id: str          # unique within the index
    meta: dict             # domain, char span, parent id (for small2big), etc.

@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

@dataclass(frozen=True)
class PipelineOutput:
    answer: str
    sources: list[RetrievedChunk]   # what was retrieved (post-rerank/repack)
    context: str                    # exact context string given to the generator

# Bridge to the evaluator — mirrors RAGBench's reference schema (see §6).
@dataclass(frozen=True)
class KeyedExample:
    question: str
    documents_sentences: list[list[tuple[str, str]]]  # [doc][sent] -> ("0a", text)
    response_sentences: list[tuple[str, str]]         # [("a", text), ...]

@dataclass(frozen=True)
class TraceScores:
    relevance: float
    utilization: float
    completeness: float
    adherence: bool
```

## 3. Component interfaces (design intent)

Each is a small class registered under a `type` string (see §7). One baseline implementation first;
variants added for ablations.

```python
class Chunker(Protocol):
    def chunk(self, documents: list[str], *, doc_ids: list[str]) -> list[Chunk]: ...
    # FixedChunker(size=512, overlap=50). Later: PGC, DFC, SentenceGroup, Semantic.

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> "np.ndarray": ...   # (n, d) float32
    @property
    def dim(self) -> int: ...

class Index(Protocol):                             # AS-BUILT (src/indexing/base.py)
    # corpus_mode set at construction: "per_example" or "pooled" (per-domain corpus)
    def add(self, chunks: list[Chunk], vectors: "np.ndarray") -> None: ...
    def search(self, query_vector: "np.ndarray", k: int = 5) -> list[RetrievedChunk]: ...
    def __len__(self) -> int: ...
    # persist()/load() to Drive are PLANNED (not built yet) — re-embedding is cheap at current scale.

class Retriever(Protocol):
    # wraps an Index; "dense" | "sparse"(BM25) | "hybrid"(RRF over both)
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]: ...

class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...
    # NoOpReranker for the "rerank: off" ablation arm.

class Repacker(Protocol):
    def pack(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...
    # forward | reverse (most-relevant last; mitigates lost-in-the-middle) | sides

class PromptBuilder(Protocol):
    def build(self, query: str, chunks: list[RetrievedChunk]) -> str: ...
    # grounding instruction + context formatting. The biggest Adherence lever — kept swappable.

class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...
    # OSS LLM (4-bit, Colab). StubGenerator(echo/templated) lets the belt run locally with no GPU.

class OutputSegmenter:                             # AS-BUILT (src/segmentation/base.py)
    def __init__(self, splitter: SentenceSplitter): ...   # swappable regex/nltk splitter
    def segment(self, doc_texts: list[str], answer: str) -> dict: ...
    # returns {"documents_sentences": [[["0a",text],...],...], "response_sentences": [["a",text],...]}
    # i.e. the RAGBench-keyed schema as plain lists (not the KeyedExample dataclass §2 sketched).
```

## 4. Pipeline assembly & flow

```python
class Pipeline:                                    # AS-BUILT (src/pipeline.py)
    def __init__(self, config: PipelineConfig): ...      # built via build_pipeline(config)
    def index_documents(self, documents: list[str], doc_ids=None) -> int: ...  # offline: chunk→embed→index
    def reset_index(self) -> None: ...                   # fresh empty index (per_example mode: clear between examples)
    def answer(self, query: str) -> dict: ...            # online → {"answer", "sources", "context"}
```

> Note: `index_documents(docs)` takes a document list (the runner feeds each example's own docs for
> `per_example` corpus mode), not a `(domain, split)` pair — domain loading lives in `data_loader.py`.

```mermaid
sequenceDiagram
    participant U as Caller
    participant P as Pipeline
    participant QT as QueryTransform?
    participant R as Retriever
    participant RR as Reranker
    participant RP as Repacker
    participant PB as PromptBuilder
    participant G as Generator
    U->>P: answer(query)
    opt optional
        P->>QT: transform(query)
    end
    P->>R: retrieve(query, k)
    R-->>P: candidates
    P->>RR: rerank(query, candidates, top_n)
    RR-->>P: top_n
    P->>RP: pack(top_n)
    RP-->>P: ordered
    P->>PB: build(query, ordered)
    PB-->>P: prompt
    P->>G: generate(prompt)
    G-->>P: answer
    P-->>U: {answer, sources, context}
```

## 5. TRACe evaluator — BUILT (real code, validated)

```python
# src/evaluator/trace.py
def total_doc_sentences(documents_sentences) -> int          # T
def relevance(relevant_keys, total_sentences) -> float       # |R| / T   (LIST length, no dedup)
def utilization(utilized_keys, total_sentences) -> float     # |U| / T
def completeness(relevant_keys, utilized_keys) -> float      # |R∩U| / |R|;  |R|==0 -> 1.0
def adherence(unsupported_response_sentence_keys) -> bool    # == (list is empty)
def score_from_reference_labels(example) -> dict             # all 4, from gold labels

# src/evaluator/validate.py
def rmse(ours, theirs) -> float
def validate_config(config, n=300) -> dict                   # RMSE/exact for fractions, acc for adherence
def validate_all(n=300) -> list[dict]                        # all 12 configs across 5 domains
```

**Critical implementation rules (learned from EDA — see HLD §8):**
- **List semantics, not set:** count R and U by raw `len(list)` to match how RAGBench computed the
  reference scores; compute `R ∩ U` as sets. Deduping R/U introduces a small systematic error.
- **`|R| == 0` → completeness = 1.0** (frequent in the legal corpus; matches reference).
- **Adherence = `len(unsupported_response_sentence_keys) == 0`.** Do *not* derive it from per-sentence
  `fully_supported` flags — those are `None`/blank in most rows (matched reference only ~32%).

**Validation result:** reproduces reference scores exactly — RMSE = 0 on relevance/utilization/
completeness and 100% adherence accuracy across all 12 configs (3,165 examples sampled).

## 6. The judge bridge ✅ (built — brick 10, `src/judge/`)

The judge produces, for *our* pipeline's output, the same labels RAGBench ships, so the validated math
in §5 can score it unchanged.

```python
# src/judge/base.py
class Judge(Protocol):
    def label(self, question: str, keyed: dict) -> dict: ...   # RAGBench label JSON
# scores_from_label(keyed, label) -> {relevance, utilization, completeness, adherence}
#   (adherence = label["overall_supported"]; fractions via trace.py)
```

- Uses the **EXACT RAGBench Appendix-7.4 labeling prompt** (verbatim, in `base.py`). A strong **open-source**
  model on Colab (`hf` judge, temperature 0, deterministic); an OpenAI judge can drop in via the same interface.
  Robust JSON parsing tolerates ```json fences / surrounding prose. `fake` judge for offline tests.
- **Cache (TODO at scale):** `hash(keyed_example) → JSON` on disk to avoid recompute.
- **Validate before trusting** (`evaluator/judge_validate.py`): run on labelled RAGBench examples, compare judge
  scores to the shipped ones (RMSE on fractions, accuracy on adherence) until agreement is acceptable.

```mermaid
flowchart LR
    PO["PipelineOutput<br/>{answer, context}"] --> SEG["OutputSegmenter"]
    SEG --> KE["KeyedExample"]
    KE --> J["Judge.label()<br/>(cached)"]
    J --> LBL["R / U / support"]
    LBL --> M["trace.py math ✅"]
    M --> TS["TraceScores"]
```

## 7. Registry & factory

```python
# src/registry.py
REGISTRY: dict[str, dict[str, type]] = {}    # REGISTRY["chunker"]["fixed"] = FixedChunker

def register(kind: str, name: str):
    def deco(cls): REGISTRY.setdefault(kind, {})[name] = cls; return cls
    return deco

# src/pipeline.py
def build_pipeline(cfg: PipelineConfig) -> Pipeline:
    chunker  = REGISTRY["chunker"][cfg.chunker.type](**cfg.chunker.params)
    # ... one lookup per stage; None config → NoOp/skip for optional stages ...
    return Pipeline(...)
```

A `None` value for an optional stage (reranker, summarizer, query transform) wires in a no-op, so the
same assembly code handles "ablate this stage OFF".

## 8. Configuration — YAML source of truth + validation + grid generator

**Decision (see HLD §9 / AI_CONTEXT §11.2):** YAML files are the source of truth (declarative,
git-diffable, double as the demo's per-domain configs). A typed schema validates them on load
(fail-fast on typos / wrong types), and a generator expands sweeps so we author *2 files, not 50*.

> **AS-BUILT (brick 9, 7 Jun):** implemented in a SINGLE `src/config.py` (the schema dataclasses live
> there, not a separate `config_schema.py`), with `load_config()` + `from_dict()` + `validate()`. Validation
> checks each stage's `type` against the registry (catches typos/unknown/missing). The **grid generator
> (`expand_grid`) is DEFERRED** — the user chose explicit per-experiment YAML files in `configs/` for now;
> the generator can be added later (the runner consumes config objects either way). The code sketch below is
> the original design intent; treat `config_schema.py`/`expand_grid` as aspirational, not current.

```python
# src/config_schema.py
@dataclass(frozen=True)
class StageConfig:
    type: str
    params: dict = field(default_factory=dict)

@dataclass(frozen=True)
class PipelineConfig:
    domain: str
    chunker: StageConfig
    embedder: StageConfig
    index: StageConfig                  # params include corpus: per_example | pooled
    retriever: StageConfig
    reranker: StageConfig | None
    repacker: StageConfig
    summarizer: StageConfig | None
    prompt: StageConfig
    generator: StageConfig
    seed: int = 42

# src/config.py
def load_config(path: str) -> PipelineConfig: ...      # parse + VALIDATE (raise on bad key/type)
def expand_grid(base: str, sweep: str) -> list[PipelineConfig]: ...  # cartesian product
```

```mermaid
flowchart LR
    BASE["base.yaml +<br/>sweep.yaml"] --> GEN["expand_grid()"]
    GEN --> CFGS["[PipelineConfig, ...]"]
    HAND["hand-written<br/>experiment.yaml"] --> VAL["load_config() + validate"]
    VAL --> CFGS
    CFGS --> FACT["build_pipeline()"]
```

Example experiment (illustrative — shows the *shape*; some types below are aspirational). **For configs
that actually validate against the current registry, see the real files in `configs/`** (e.g.
`grounded_rerank.yaml`) and `configs/README.md`. Registered types today: chunker `fixed`/`none`;
embedder `minilm`/`sentence_transformer`; index `faiss`; retriever `dense`; reranker `cross_encoder`/`none`;
repacker `forward`/`reverse`/`sides`; prompt `grounded`/`minimal`/`grounded_complete`; generator
`ollama`/`hf`/`echo`; splitter `regex`/`nltk`; judge `ollama`/`hf`/`fake`.

```yaml
domain: Legal
chunker:    { type: fixed,  size: 512, overlap: 50 }
embedder:   { type: minilm }
index:      { type: faiss, corpus_mode: per_example }   # per_example | pooled
retriever:  { type: dense, k: 20 }
reranker:   { type: cross_encoder, top_n: 5 }           # null to ablate OFF
repacker:   { type: reverse }                           # forward | reverse | sides
prompt:     { type: grounded }
generator:  { type: ollama, model: llama3.1:8b }     # local (Mac); or type: hf for Colab. NON-Chinese only.
splitter:   { type: regex }                             # bridge to the judge
```

> Note: the as-built `PipelineConfig` (`src/config.py`) now HAS optional `summarizer` and `query_classifier`
> fields (both wired into `src/pipeline.py` — summarizer at Stage 5, query_classifier at Stage 0, each a
> no-op / skipped when absent) and *adds* a required `splitter` (the segmenter's strategy). `config_id`
> accordingly has 9 stage slots (summarizer at position 7). `src/config.py` is the source of truth.

## 9. Experiment runner (produces the deliverable matrix)

```python
# src/runner.py — AS-BUILT
def run_experiment(cfg, examples, *, segmenter, judge=None, corpus_docs=None) -> dict:
    # CORPUS MODE branches on cfg.index.params['corpus_mode']:
    #   'per_example' (default): for each ex → reset_index → index_documents(ex's own docs) →
    #       answer → segment → [judge → score]. Matches the reference-score universe.
    #   'pooled': build the index ONCE from a shared corpus (corpus_docs if given, else the
    #       dedup'd union of the examples' docs), NO reset between examples → every question
    #       retrieves from the whole corpus (real needle-in-haystack RAG).
    # returns one row: {config_id, domain, stage types, n, n_scored, mean TRACe scores, scoring}
    # judge=None → answers only (scoring="pending"); a Judge object → real scores.
    # A judge that emits unparseable JSON on one example is SKIPPED + counted (n - n_scored), not fatal.

def run_named_matrix(grid, examples_for, out_csv, *, segmenter=None, judge=None, corpus_for=None):
    # loop (config_name, cfg); examples_for(cfg) supplies that config's eval examples.
    # corpus_for(cfg) (optional) supplies the pooled shared corpus for a domain (None → per-example).
    # writes one config_NAME-keyed row per (config_name, domain) AS IT FINISHES (reopen-per-row,
    # f.flush) and SKIPS already-done pairs → RESUMABLE + file-swap-safe.
    # (run_matrix() is the older config_id-keyed twin; build_grid() expands raw configs × domains.)
```
> ⚠️ **Pooled caveat:** in `pooled` mode our retrieval universe ≠ the reference's per-question
> docs, so relevance/utilization/completeness are valid as OUR-OWN scores but NOT comparable to
> the RAGBench reference (adherence still is). Run pooled into a separate output CSV.

Each row records the config's stage types + its mean scores, so the results matrix is reproducible and
diffable. One component changes at a time across rows — that is what makes the matrix interpretable.
(Notebook 04 adds a `config_name` column keyed on the YAML filename, since `config_id` is built from
stage *types* and would collide for two configs differing only in a param.)

## 10. RGB evaluator (Task 2 — Phase 3) ✅ built

RGB is the whole benchmark *harness* — prompt construction, per-ability document mixing, answer
matching, and metric aggregation — not just a metrics file. So (unlike the pure `evaluator/trace.py`
math) it lives as a **top-level pure core `src/rgb.py`** plus a thin I/O runner and its own test file.
*(Deviation from the original plan, which sketched `src/evaluator/rgb.py`; recorded here for
transparency. The harness spans prompt+mixing+metrics, so a top-level module is the more honest home.)*

```
src/rgb.py                 # ✅ PURE core — no I/O, no model, unit-testable
scripts/run_rgb_eval.py    # ✅ I/O + loop runner over the core (load data → generate → score → persist)
tests/check_rgb.py         # ✅ 19 offline checks pinning the scoring semantics (house check_* style)
```

```python
# src/rgb.py — the pure core
build_prompt(query, docs) -> str                    # Figure-3 prompt: system rules + docs + question
build_closed_book_prompt(query) -> str              # no-doc prompt for counterfactual Acc baseline

check_answer(response, answer) -> bool              # strict AND over sub-answers; ANY over variants
is_rejection(response) -> bool                      # EXACT substring "insufficient information"
detects_error(response) -> bool                     # EXACT substring "factual errors"

mix_noise_docs(example, noise_rate, ...)            # neg=ceil(passage_num*rate); rate 1.0 = all-negative (rejection)
mix_integration_docs(example, noise_rate, ...)      # ONE doc per sub-answer cluster first → never starves a hop
mix_counterfactual_docs(example, ...)               # all-wrong docs at the standard setting

accuracy(flags) / rejection_rate(flags)             # noise + integration / negative rejection
counterfactual_metrics(records) -> {acc_doc, error_detection_rate, error_correction_rate, ...}
```

Key semantics (all verified against the paper + reference `evalue.py`, and pinned by tests):
- **Matching is case-insensitive *substring*, not exact match** — the dataset ships each answer with
  many surface variants (e.g. 8 date formats), so a substring test needs no date/number normalization.
- **Rejection / error-detection match the exact instructed phrases only** — synonym matchers would count
  a hedge-that-still-answers or a self-reference as a success and inflate the score.
- **Counterfactual reports four metrics** (brief's page-4 table): **Acc** (closed-book parametric
  baseline), **Acc_doc** (with wrong docs), **ED** (detection rate), **CR** (correction rate — *conditional
  on detection*: `correct∧detected / detected`, defined 0 when nothing is detected).
- **Reproducible:** per-example doc mixing is seeded (`2333`); every metric is deterministic — **no judge**.

Runner: `--backend {ollama,groq,echo}`, `--gen-model`, `--n`, `--ability`, `--noise-rates`. Answers persist
to a JSONL store keyed by `(ability, model, noise_rate, question_id)`, so runs are **resumable** — a slow
local or paid Groq generation is never repeated. Evaluated over ≥3 open-source LLMs (English split).

## 11. Error handling & testing

- **Validation-first:** `load_config` raises on malformed config; the runner catches per-experiment
  failures, logs them, and continues so one bad run does not abort a long grid.
- **Determinism:** seeds fixed; generator temperature 0 for evaluation runs.
- **Unit tests:** the TRACe math is tested by reproducing reference scores (already passing);
  components get small interface tests; the judge gets a label-vs-reference validation harness.
- **Local-first:** `StubGenerator` + small embedders let the whole pipeline run on CPU before any
  Colab/GPU work, so wiring bugs are caught cheaply.

---

*Companion document: [`HLD.md`](./HLD.md) — goals, constraints, system context, deployment.*
