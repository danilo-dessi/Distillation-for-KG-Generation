# Distillation-for-KG-Generation

This repository contains the data collection pipelines, teacher–student knowledge distillation scripts, zero-shot LLM baselines, and evaluation frameworks for the paper: **Knowledge Distillation from Large Language Models for Scientific Knowledge Extraction**.

**Models & Data:** Trained student checkpoints and evaluation artifacts will be released via Zenodo upon publication (anonymized during peer review).

---

## Authors & Citation

*Anonymous for double-blind peer review.*

---

## Environment Setup

Create a `.env` file in the repository root with your API credentials (do not commit `.env` to version control):

```env
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
OPENALEX_MAILTO=your_email@example.com
```

Run scripts from `src/` so relative paths (`./data/`, `./models/`, `./eval/`, `./eval_two_stage/`, and `../resources/`) resolve as configured.

To unpack the archived evaluation data before running evaluation or analysis scripts:

```bash
unzip eval.zip -d src/
```

---

## Paper-to-Script Mapping

| Paper Table / Config | Description | Script(s) |
| :--- | :--- | :--- |
| **Table 1** | 2025 silver-standard distillation corpora | `1_balanced_fetcher.py`, `2_ner_*.py`, `4_rel_*.py`, `3_4_silver_data_stats.py` |
| **Table 3** | NER student distillation fidelity (`seqeval`) | `3_train_NER_research.py` |
| **Table 4** | RE student distillation fidelity (5:1 negative sampling) | `5_train_RE_research.py` |
| **Tables 5–6** | January 2026 evaluation corpus & distilled triple distributions | `6_fecther_openalex.py`, `7_NER_apply.py`, `8_RE_apply.py`, `9_sample_eval.py`, `9_1_statistics.py` |
| **Baseline `v1`** | Matched two-stage zero-shot LLM extraction (NER → RE) | `10_4_gemini_two_stage.py`, `10_5_deepseek_two_stage.py`, `10_6_gpt4omini_two_stage.py`, `10_7_clean_two_stage_exports.py` |
| **Baseline `v2`** | Single-pass joint zero-shot prompting (standard) | `10_1_gemini_zero_shot.py`, `10_1_deepseek_zero_shot.py`, `10_1_gpt4o_zero_shot.py` |
| **Baseline `v3`** | Single-pass joint strict-ontology prompting | `10_1_gemini_zero_shot_v2.py`, `10_1_deepseek_zero_shot_v2.py`, `10_1_gpt4o_zero_shot_v2.py` |
| **Tables 7–10** | Chunked LLM-as-a-judge evaluation, τ ∈ [0.50, 0.95] sweep, & 10×10 Jaccard matrix | `11_1_judge_eval_clean.py`, `11_2_judge_two_stage.py`, `12_eval_two_stage.py` (per-relation breakdowns: `12_eval.py`) |
| **Tables 11–12** | Blind human expert evaluation (N = 400), Fleiss' κ, Wilson CIs, & judge-vs-human audit | `13_sample_for_human_eval.py`, `13_manual_eval_analyzer.py` |
| **Table 13** | Token usage & API cost scaling (`v1`, `v2`, `v3`) | `14_scalability_metrics.py` |

*(Notes: Table 2 reports model parameter counts and context-window limits from documentation. Legacy filenames for the single-pass strict-ontology baselines retain the `_v2` suffix on disk while corresponding to **`v3`** in the manuscript; the two-stage scripts `10_4`–`10_7` correspond to **`v1`**.)*

---

## Directories

### `src/`

#### Stage 1 — Distillation Corpus & Silver-Standard Annotation (2025)
* **`1_balanced_fetcher.py`**: Queries the OpenAlex API via daily stratified sampling (10 AI papers/day across 2025) using structured concept/subfield filters and major publisher lineages to build `./data/balanced_papers_2025.json`.
* **`2_ner_deepseek.py`**: Asynchronous teacher NER annotator querying DeepSeek-V3 (`deepseek-chat`, T = 0.1) in JSON mode with Pydantic validation across the six canonical entity types.
* **`2_ner_gemini_research.py`**: Asynchronous teacher NER annotator querying Gemini-2.5 Flash (T = 0.1) with structured JSON output schemas.
* **`2_ner_openai_research.py`**: Asynchronous teacher NER annotator querying GPT-4o mini (T = 0.1) using OpenAI structured outputs.
* **`3_4_silver_data_stats.py`**: Computes deduplicated abstract, entity, and relationship counts (plus coverage) across the three teacher silver-standard datasets (Table 1).
* **`4_rel_deepseek.py`**: Asynchronous teacher RE annotator querying DeepSeek-V3 (T = 0.0) over teacher-extracted entities using the 12-predicate ontology in `../resources/relationships.json`.
* **`4_rel_gemini.py`**: Asynchronous teacher RE annotator querying Gemini-2.5 Flash (T = 0.0) over teacher-extracted entities with Pydantic schema enforcement.
* **`4_rel_openai.py`**: Asynchronous teacher RE annotator querying GPT-4o mini (T = 0.0) over teacher-extracted entities using OpenAI structured outputs.

#### Stage 2 — Student Fine-Tuning
* **`3_train_NER_research.py`**: Fine-tunes transformer encoders (`SciBERT`, `CS-RoBERTa`, `SciDeBERTa-full`) for token-level NER using character-offset BIO alignment (70/10/20 split, seed 42, 50 epochs, batch size 8, LR 3e-5) and reports exact-span `seqeval` metrics on the held-out 20% test split (Table 3).
* **`5_train_RE_research.py`**: Fine-tunes transformer encoders for 13-class single-label RE (12 canonical predicates + `NO_RELATION`) with a 5:1 negative-to-positive sampling ratio (70/10/20 split, seed 42, batch size 16, LR 2e-5, early stopping patience 3) and writes `classification_report.txt` on the held-out 20% test split (Table 4).

#### Stage 3 — Unseen Corpus Extraction (January 2026)
* **`6_fecther_openalex.py`**: Bulk-downloads unseen January 2026 AI abstracts from OpenAlex using the same taxonomy, publisher, and quality filters (`./data/papers_2026_01.json`).
* **`7_NER_apply.py`**: Applies the fine-tuned NER student (`SciDeBERTa-full`) to unseen abstracts with boundary expansion, acronym resolution, confidence filtering (τ = 0.70), and overlap deduplication.
* **`8_RE_apply.py`**: Applies the fine-tuned RE student (`SciDeBERTa-full`, distilled from DeepSeek-V3) over all ordered entity-pair permutations per abstract and retains non-`NO_RELATION` predictions with softmax probability ≥ 0.70.
* **`9_sample_eval.py`**: Selects the 1,000 information-dense evaluation abstracts (4–15 distilled triples ranked by predicate diversity, average confidence, and triple count) and exports `./eval/pipeline_eval.json`.
* **`9_1_statistics.py`**: Computes entity-type and predicate distributions over `./eval/pipeline_eval.json` (Tables 5–6).

#### Stage 4 — Zero-Shot LLM Baselines
* **`10_1_deepseek_zero_shot.py`**: Single-pass joint zero-shot extractor for DeepSeek-V3 using the standard predicate list (configuration **`v2`**).
* **`10_1_gemini_zero_shot.py`**: Single-pass joint zero-shot extractor for Gemini-2.5 Flash using the standard predicate list (configuration **`v2`**).
* **`10_1_gpt4o_zero_shot.py`**: Single-pass joint zero-shot extractor for GPT-4o mini using the standard predicate list (configuration **`v2`**).
* **`10_1_deepseek_zero_shot_v2.py`**: Single-pass joint zero-shot extractor for DeepSeek-V3 with explicit JSON ontology definitions injected into the prompt (configuration **`v3`**).
* **`10_1_gemini_zero_shot_v2.py`**: Single-pass joint zero-shot extractor for Gemini-2.5 Flash with explicit JSON ontology definitions injected into the prompt (configuration **`v3`**).
* **`10_1_gpt4o_zero_shot_v2.py`**: Single-pass joint zero-shot extractor for GPT-4o mini with explicit JSON ontology definitions injected into the prompt (configuration **`v3`**).
* **`10_4_gemini_two_stage.py`**: Matched two-stage zero-shot NER (T = 0.1) → RE (T = 0.0) extractor for Gemini-2.5 Flash with self-reported RE confidence scores, writing outputs to `./eval_two_stage/` (configuration **`v1`**).
* **`10_5_deepseek_two_stage.py`**: Matched two-stage zero-shot NER (T = 0.1) → RE (T = 0.0) extractor for DeepSeek-V3 with self-reported RE confidence scores, writing outputs to `./eval_two_stage/` (configuration **`v1`**).
* **`10_6_gpt4omini_two_stage.py`**: Matched two-stage zero-shot NER (T = 0.1) → RE (T = 0.0) extractor for GPT-4o mini with self-reported RE confidence scores, writing outputs to `./eval_two_stage/` (configuration **`v1`**).
* **`10_7_clean_two_stage_exports.py`**: Post-processes Stage 2 two-stage outputs (`stage2_re_*.json`) by stripping stray `(EntityType)` suffixes, deduplicating triples (keeping maximum confidence), and exporting raw, schema-valid, and τ ≥ 0.70 subsets (`*_v2_two_stage_{raw,schema,conf07}.json`).

#### Stage 5 — Automated Judging, Human Evaluation & Scalability
* **`11_1_judge_eval_clean.py`**: Unified chunked LLM-as-a-judge runner (`--judge {deepseek,gemini,openai,all}`) grading `./eval/` extractions at T = 0.0 in chunks of at most 30 triples with short chunk-local IDs (`T0`, `T1`, ...), case-insensitive deduplication, and `judge_failed` retry tracking.
* **`11_2_judge_two_stage.py`**: Runs the same chunked judging protocol over `./eval_two_stage/` extractions (`--judge {deepseek,gemini,openai,all}`), reusing `./eval/` judge scores as a read-only cache (supports `--repair-suspect`).
* **`12_eval.py`**: Computes per-relation precision/recall/F1 breakdowns, summary metrics, and pairwise Jaccard overlap for `./eval/` extractions against a specified judge file (`--judge-file`).
* **`12_eval_two_stage.py`**: Combines clean `./eval/` and `./eval_two_stage/` judge scores (skipping stale `from_cache` entries), computes pooled-reference precision, recall, F1, and hallucination rates across all 10 configurations and three judges (Tables 7–9), runs the τ ∈ [0.50, 0.95] confidence sweep, and outputs the judge-independent 10×10 pairwise Jaccard matrix (Table 10; `./eval_two_stage/overlap_jaccard_10x10.csv`).
* **`13_sample_for_human_eval.py`**: Performs stratified sampling (`MIN_PER_PREDICATE = 5`, `RANDOM_SEED = 42`, prioritizing rare predicates across distinct abstracts) to generate the blind 400-triple Excel workbook (`./eval/human_annotation_sample.xlsx`) with highlighted entities and `0`/`1` dropdown validation.
* **`13_manual_eval_analyzer.py`**: Computes majority-vote ground truth, Fleiss' κ, per-system precision with 95% Wilson CIs, global χ² and Holm–Bonferroni Fisher's exact tests (Table 11), and audits all three LLM judges against human consensus via confusion matrices (`TP`, `FN`, `FP`, `TN` for specificity), accuracy, precision, recall, F1, Cohen's κ, and McNemar's exact test (Table 12).
* **`14_scalability_metrics.py`**: Unified token and cost analyzer using `tiktoken` (`gpt-4o-mini` encoding) to compute average input/output tokens, projected per-1k and per-1M abstract API costs (June 26, 2026 pricing), and cost per 1,000 extracted triples across all nine zero-shot LLM configurations (`v1`, `v2`, `v3`) in Table 13.

---

### `resources/`

* **`aikg_schema`**: Formal OWL ontology (Turtle syntax) for the Scientific AI Knowledge Graph, defining the six scientific entity classes and reified statement properties.
* **`relationships.json`**: Closed-world vocabulary of the 12 canonical predicates (`USES`, `PRODUCES`, `ANALYZES`, `INCLUDES`, `IS_A`, `COMPARES_TO`, `INFLUENCES`, `SHOWS`, `IDENTIFIES`, `ADDRESSES`, `EVALUATED_ON`, `ACHIEVES`) with explicit definitions and examples.

---

### `eval.zip` (Evaluation Outputs)

Archives both evaluation directories so all analysis scripts can be reproduced without re-querying commercial LLM APIs:

* **`eval/`**: Contains `pipeline_eval.json`, the six single-pass zero-shot extraction files (`v2` and `v3`), the three clean chunked `*_judge_results.json` files produced by `11_1_judge_eval_clean.py`, generated CSV/TXT reports, and `human_annotation_sample.xlsx` (the blind 400-triple workbook with independent ratings from three domain experts).
* **`eval_two_stage/`**: Contains `stage1_ner_*.json`, `stage2_re_*.json`, the cleaned `*_v2_two_stage_{raw,schema,conf07,stats}.json` exports (`v1`), the three `*_judge_results.json` files from `11_2_judge_two_stage.py`, `*_two_stage_{summary,conf_sweep}.csv`, `*_two_stage_report.txt`, and `overlap_jaccard_10x10.csv`.
