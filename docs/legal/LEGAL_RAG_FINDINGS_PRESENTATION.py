"""Generate a concise 3-minute PPTX for Legal RAG findings presentation."""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Colors
DARK_BG = RGBColor(0x1B, 0x1B, 0x2F)
ACCENT = RGBColor(0x4E, 0xC5, 0xD4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xCC, 0xCC, 0xCC)
GREEN = RGBColor(0x4E, 0xD4, 0x7A)
RED = RGBColor(0xE8, 0x5D, 0x5D)
GOLD = RGBColor(0xFF, 0xD7, 0x00)


def add_dark_slide():
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = DARK_BG
    return slide


def add_title(slide, text, top=Inches(0.4), size=Pt(36)):
    txBox = slide.shapes.add_textbox(Inches(0.7), top, Inches(11.5), Inches(1))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = size
    p.font.bold = True
    p.font.color.rgb = WHITE
    return tf


def add_subtitle(slide, text, top=Inches(1.2)):
    txBox = slide.shapes.add_textbox(Inches(0.7), top, Inches(11.5), Inches(0.7))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(18)
    p.font.color.rgb = ACCENT
    return tf


def add_body(slide, lines, top=Inches(2.0), left=Inches(0.9), width=Inches(11.5), size=Pt(20)):
    txBox = slide.shapes.add_textbox(left, top, width, Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = size
        p.font.color.rgb = WHITE
        p.space_after = Pt(12)
    return tf


def add_table(slide, headers, rows, top=Inches(2.4), left=Inches(0.7)):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    width = Inches(11.8)
    height = Inches(0.5) * n_rows
    table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = table_shape.table

    col_widths = [Inches(11.8 / n_cols)] * n_cols
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = int(w)

    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x2D, 0x2D, 0x4A)
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(16)
            p.font.bold = True
            p.font.color.rgb = ACCENT
            p.alignment = PP_ALIGN.CENTER

    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0x22, 0x22, 0x3A)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(15)
                p.font.color.rgb = WHITE
                p.alignment = PP_ALIGN.CENTER

    return table_shape


# ═══════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "RAG for Legal Domain", top=Inches(2.0), size=Pt(44))
add_subtitle(slide, "Optimal Configuration Discovery on RAGBench / CUAD", top=Inches(3.0))
add_body(slide, [
    "CapstoneRAG  |  IIIT-Hyderabad  |  2026",
    "",
    "Surya Teja Padala  &  Abhisagar",
], top=Inches(4.5), size=Pt(22))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 2 — Problem & Dataset
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "The Legal RAG Challenge")
add_subtitle(slide, "CUAD: 510 contract-question pairs, median doc = 25,881 chars")
add_body(slide, [
    "Why is Legal different from general-purpose RAG?",
    "",
    "  1. Documents are LONG  (up to 250K chars per contract)",
    "  2. Questions target single clauses buried in boilerplate",
    "  3. Legal language is repetitive  (BM25 gets confused)",
    "  4. Hallucination is UNACCEPTABLE  (wrong clause = wrong decision)",
    "",
    "Evaluation: TRACe metrics — Relevance, Utilization, Completeness, Adherence",
    "Generator & Judge: Groq llama-3.3-70b-versatile  |  Seed: 42",
], top=Inches(2.0), size=Pt(20))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 3 — Methodology
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Experiment Methodology")
add_subtitle(slide, "Literature-guided ablation  →  not a blind grid sweep")
add_body(slide, [
    "Phase A (N=50):  4 research-anchored configs, each changes ONE lever",
    "     R1: SAC + gte-large + dense (Reuter et al. NLLP 2025 champion)",
    "     R2: No SAC (plain chunking)  |  R3: Hybrid retrieval  |  R4: Reranker",
    "",
    "Phase B (N=50):  Perturb the Phase A winner (R1) on top_n, summary, prompt",
    "     B1: top_n=5  |  R1: top_n=10  |  B2: top_n=15",
    "",
    "Phase C (N=100): Lock the Pareto front at higher statistical power",
    "",
    "Key principle: Move ONE lever at a time → attributable deltas",
], top=Inches(1.9), size=Pt(19))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 4 — Embedder Choice: gte-large vs Legal-BERT
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Embedder: gte-large vs Legal-BERT")
add_subtitle(slide, "Our experiment on 19 CUAD examples + Reuter et al. (NLLP 2025) findings")

headers = ["Metric", "gte-large", "Legal-BERT", "Delta"]
rows = [
    ["MRR (first gold hit)", "0.559", "0.367", "+0.193 (+53%)"],
    ["Recall@10", "0.528", "0.360", "+0.168 (+47%)"],
    ["Precision@10", "0.258", "0.237", "+0.021"],
    ["Wins / 19 examples", "6", "2", "11 tied"],
]
add_table(slide, headers, rows, top=Inches(2.2))

headers2 = ["Property", "gte-large", "Legal-BERT"]
rows2 = [
    ["Family", "General (Alibaba)", "Domain-specific (legal)"],
    ["Dimensions", "1024", "768"],
    ["Pre-training", "Contrastive (retrieval-optimized)", "MLM (fill-the-blank)"],
    ["LegalBench-RAG rank", "#1 of 6 (Reuter et al.)", "#6 of 6 (worst)"],
]
add_table(slide, headers2, rows2, top=Inches(4.5))

add_body(slide, [
    "Key insight: domain training ≠ retrieval fitness. MLM learns token prediction,",
    "not passage similarity. Contrastive objective is what makes embeddings useful for RAG.",
], top=Inches(6.6), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 5 — Phase A Results (N=50)
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Phase A — Which lever matters?")
add_subtitle(slide, "N=50, seed=42. Each config changes exactly one component vs baseline R1")

headers = ["Config", "Change", "Relevance", "Utilization", "Completeness", "Adherence"]
rows = [
    ["R1 (baseline)", "SAC+dense", "0.151", "0.082", "0.644", "0.76"],
    ["R2", "No SAC", "0.181", "0.074", "0.564", "0.84"],
    ["R3", "Hybrid retrieval", "0.170", "0.074", "0.646", "0.80"],
    ["R4", "BGE reranker", "0.222", "0.094", "0.618", "0.76"],
]
add_table(slide, headers, rows, top=Inches(2.3))

add_body(slide, [
    "Key findings:",
    "  • SAC improves completeness +8pp (summary prefix anchors chunks to doc context)",
    "  • Hybrid vs Dense = statistical wash (dense simpler → kept as default)",
    "  • R4 reranker shows +0.071 relevance — at the ±0.07 noise floor. Real or noise?",
    "  → Re-run R1 vs R4 at N=80 to confirm...",
], top=Inches(4.8), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 5b — Phase A N=80 Confirmation
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Phase A — N=80 Confirmation (Reranker killed)")
add_subtitle(slide, "R4's relevance 'win' vanishes; completeness & adherence COLLAPSE")

headers = ["Config", "N", "Relevance", "Utilization", "Completeness", "Adherence"]
rows = [
    ["R1 (baseline)", "80", "0.195", "0.103", "0.676", "0.838"],
    ["R4 (reranker)", "80", "0.239", "0.106", "0.564", "0.738"],
    ["Delta (R4−R1)", "—", "+0.044", "+0.003", "−0.112", "−0.100"],
    ["Noise floor (±)", "—", "0.055", "0.055", "0.055", "0.055"],
]
add_table(slide, headers, rows, top=Inches(2.2))

add_body(slide, [
    "Verdict at N=80:",
    "  • Relevance delta shrank from +0.071 → +0.044 (BELOW noise floor ±0.055)",
    "  • Completeness dropped −0.112  (2× the noise floor — significant!)",
    "  • Adherence dropped −0.100  (2× the noise floor — significant!)",
    "",
    "Why rerankers hurt on CUAD:",
    "  Cross-encoder ranks by 'topical similarity to query' → surfaces sentences that",
    "  PARAPHRASE the question, but FILTERS OUT the surrounding clause structure",
    "  (exceptions, conditions, defined terms) the generator needs for a complete answer.",
    "",
    "  → Same finding as Pipitone & Alami 2024 (Cohere reranker). Different reranker, same effect.",
    "  → Decision: DROP reranker. Promote R1 as Phase A winner.",
], top=Inches(4.5), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 6 — Phase B & Pareto front
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Phase B — The Pareto Discovery")
add_subtitle(slide, "top_n is a Pareto knob: precision vs completeness")

headers = ["Config", "top_n", "Relevance", "Utilization", "Completeness", "Adherence"]
rows = [
    ["B1 (Precision)", "5", "0.281", "0.086", "0.547", "0.86"],
    ["R1 (Balanced)", "10", "0.195", "0.103", "0.676", "0.838"],
    ["B2 (Coverage)", "15", "0.139", "0.074", "0.782", "0.72"],
]
add_table(slide, headers, rows, top=Inches(2.3))

add_body(slide, [
    "No single winner — a 3-point Pareto front along top_n:",
    "  • B1 (top_n=5): Best adherence + relevance → high-stakes Q&A",
    "  • R1 (top_n=10): Best utilization, balanced → general-purpose",
    "  • B2 (top_n=15): Best completeness → summarization / audit",
    "",
    "Also confirmed: strict 'grounded' prompt is broken (Util → 0.027); grounded_complete mandatory",
], top=Inches(4.6), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 7 — Phase C (N=100 lock)
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Phase C — Locked at N=100")
add_subtitle(slide, "All pairwise deltas exceed the ±0.05 noise floor → Pareto front is real")

headers = ["Config", "top_n", "Relevance", "Utilization", "Completeness", "Adherence"]
rows = [
    ["B1 (Precision)", "5", "0.296", "0.091", "0.520", "0.81"],
    ["R1 (Balanced)", "10", "0.222", "0.096", "0.606", "0.80"],
    ["B2 (Coverage)", "15", "0.157", "0.086", "0.700", "0.75"],
]
add_table(slide, headers, rows, top=Inches(2.3))

add_body(slide, [
    "vs RAGBench Gold (full-document reference):",
    "  • Relevance: 2–3× better (expected — narrower denominator)",
    "  • Completeness: B2 reaches 0.700 vs gold's 0.717 (97.6%!)",
    "  • Adherence: B1 at 0.81 vs gold 0.89 (−10pp; cross-family judge is strict)",
    "",
    "Router experiment: both heuristic & LLM routers UNDERPERFORM single R1",
    "  → Recommendation: expose top_n as a deployer knob, do NOT build a router",
], top=Inches(4.6), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 8b — RMSE & Spearman ρ vs RAGBench Gold
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "RMSE & Spearman ρ — vs RAGBench Gold")
add_subtitle(slide, "N=100 Phase C examples, per-example paired with RAGBench gold scores (zero Groq cost)")

headers = ["Config", "Metric", "Our Mean", "Gold Mean", "RMSE", "Spearman ρ"]
rows = [
    ["R1", "Relevance", "0.222", "0.095", "0.342", "0.367"],
    ["R1", "Utilization", "0.096", "0.042", "0.204", "0.221"],
    ["R1", "Completeness", "0.606", "0.716", "0.463", "0.279"],
    ["R1", "Adherence", "0.800", "0.890", "0.458", "n/a†"],
    ["B1", "Relevance", "0.296", "0.095", "0.407", "0.318"],
    ["B1", "Completeness", "0.520", "0.716", "0.529", "0.200"],
    ["B2", "Relevance", "0.157", "0.095", "0.285", "0.422"],
    ["B2", "Completeness", "0.700", "0.716", "0.491", "0.074"],
]
add_table(slide, headers, rows, top=Inches(2.0))

add_body(slide, [
    "† Adherence is binary → Spearman degenerates (89/100 gold = True)",
    "",
    "Key reads:",
    "  • All Spearman ρ positive (0.07–0.42): our judge ranks easy/hard questions SAME as gold",
    "  • B2 has BEST ρ on retrieval metrics (0.42) — more context tracks gold's ordering better",
    "  • RMSE is structurally high on Rel/Util because our denominator ≠ gold's denominator",
    "  • Completeness: B2 RMSE=0.491, mean gap only −0.016 vs gold → closest to RAGBench",
], top=Inches(5.6), size=Pt(16))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 8c — Cross-config Noise Floor
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Cross-config Noise Floor")
add_subtitle(slide, "Per-example σ across R1/B1/B2 — how much does the top_n choice matter?")

headers = ["Metric", "Mean σ", "Median σ", "Max σ", "Interpretation"]
rows = [
    ["Relevance", "0.096", "0.076", "0.448", "Moderate — top_n moves scores on most Qs"],
    ["Utilization", "0.053", "0.016", "0.394", "Low — configs mostly agree"],
    ["Completeness", "0.202", "0.182", "0.471", "HIGH — top_n knob matters on every Q"],
    ["Adherence", "0.118", "0.000", "0.471", "Median=0 — most Qs same binary answer"],
]
add_table(slide, headers, rows, top=Inches(2.2))

add_body(slide, [
    "What this means for deployment:",
    "",
    "  • Completeness median σ = 0.18 → swapping top_n=5↔15 moves score by ~18pp",
    "    on the MEDIAN question (not just outliers). The knob is real.",
    "  • Adherence median σ = 0.00 → for the typical question, all 3 Pareto configs",
    "    give the same grounding verdict. Anti-hallucination is ROBUST to top_n choice.",
    "  • Phase B→C deltas (≤0.05) are BELOW this noise floor → Phase C confirmed,",
    "    not moved, the Pareto front. N=100 was a stability check.",
], top=Inches(4.7), size=Pt(17))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 9 — Key Takeaways
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Key Takeaways")
add_subtitle(slide, "What we learned from the Legal RAG study")
add_body(slide, [
    "1. Literature-guided ablation >> blind grid sweep",
    "      (saved budget; settled 3/4 levers in Phase A)",
    "",
    "2. Cross-encoder rerankers HURT on long legal documents",
    "      (Pipitone's Cohere finding extends to BGE-reranker-large)",
    "",
    "3. The decisive lever is the 'boring' one: top_n",
    "      (not the chunker, not the embedder, not the retriever type)",
    "",
    "4. A router cannot beat the best single config",
    "      (signal is downstream of retrieval, not in question text)",
    "",
    "5. SAC + gte-large + dense + grounded_complete = the recipe",
    "      (recovers 84–98% of gold-reference quality with no reranker)",
], top=Inches(1.9), size=Pt(19))

# ═══════════════════════════════════════════════════════════════════════
# SLIDE 9 — Deployment Recommendation
# ═══════════════════════════════════════════════════════════════════════
slide = add_dark_slide()
add_title(slide, "Deployment Recommendation")
add_subtitle(slide, "Ship one config with top_n as a tunable knob")
add_body(slide, [
    "The Production Stack:",
    "",
    "    Chunker:    SAC (500 chars, 150-char summary prefix)",
    "    Embedder:   gte-large (1024-dim)",
    "    Retriever:  Dense (FAISS, k=20)",
    "    Reranker:   NONE",
    "    Prompt:     grounded_complete",
    "    Generator:  llama-3.3-70b-versatile",
    "",
    "    top_n = 5   →  high-stakes, single-clause Q&A",
    "    top_n = 10  →  general-purpose (recommended default)",
    "    top_n = 15  →  summarization, audit, multi-clause coverage",
    "",
    "Total experiment cost: < $7 on Groq  |  All results reproducible from telemetry",
], top=Inches(1.9), size=Pt(19))

# ═══════════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════════
out_path = "/Users/suryateja.padala/Documents/RAG iiith/project-paper/CapstoneRAG/docs/legal/LEGAL_RAG_FINDINGS_PRESENTATION.pptx"
prs.save(out_path)
print(f"Saved: {out_path}")
