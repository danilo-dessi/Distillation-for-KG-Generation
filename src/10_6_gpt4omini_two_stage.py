# -*- coding: utf-8 -*-
# 10_6_gpt4omini_two_stage.py
"""
Two-stage Zero-Shot GPT-4o mini extraction (LLM-NER -> LLM-RE) on the
1,000 January 2026 evaluation abstracts, matching the two-stage decomposition
of the distilled SLM pipeline and adding self-reported RE confidence scores.

Outputs are saved in ./eval_two_stage/ to avoid modifying ./eval/ before judging.
"""

import os
import json
import time
import asyncio
import openai
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# ==============================================================================
# PYDANTIC SCHEMAS (Strict-mode safe for OpenAI Structured Outputs)
# ==============================================================================
class Entity(BaseModel):
    name: str = Field(description="The exact text span of the entity from the abstract.")
    type: str = Field(description="The classification category of the entity.")

class PaperNERResult(BaseModel):
    paper_id: str = Field(description="The ID of the paper provided in the prompt.")
    entities: list[Entity]

class BatchNERResult(BaseModel):
    results: list[PaperNERResult]

class ScoredTriple(BaseModel):
    subject: str = Field(description="Must exactly match a provided entity name.")
    relationship: str = Field(description="The canonical relationship type.")
    object: str = Field(description="Must exactly match a provided entity name.")
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0 indicating how explicitly and unambiguously the abstract supports this relationship."
    )

class RelationExtractionResult(BaseModel):
    relationships: list[ScoredTriple]

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CONFIG = {
    "INPUT_FILE": "./eval/pipeline_eval.json",
    "ONTOLOGY_FILE": "../resources/relationships.json",
    "OUT_DIR": "./eval_two_stage",
    "STAGE1_NER_FILE": "./eval_two_stage/stage1_ner_openai.json",
    "STAGE2_RE_FILE": "./eval_two_stage/stage2_re_openai.json",
    "EXPORT_RAW": "./eval_two_stage/openai_v2_two_stage_raw.json",
    "EXPORT_SCHEMA": "./eval_two_stage/openai_v2_two_stage_schema.json",
    "EXPORT_CONF07": "./eval_two_stage/openai_v2_two_stage_conf07.json",
    "STATS_FILE": "./eval_two_stage/openai_v2_two_stage_stats.json",

    "MODEL_NAME": "gpt-4o-mini",
    "NER_BATCH_SIZE": 10,
    "NER_CONCURRENCY_LIMIT": 5,
    "RE_CONCURRENCY_LIMIT": 4, # Kept conservative for 200k TPM limit
    "SAVE_INTERVAL": 25,
    "CONFIDENCE_THRESHOLD": 0.70,

    "ENTITY_DEFINITIONS": {
        "Task": "Applications, goals, or broader fields of study.",
        "Model": "Specific, named architectures or systems.",
        "Algorithm": "Theoretical methods, techniques, or general architecture families.",
        "Dataset": "Named data collections or benchmarks.",
        "Metric": "Performance measures or evaluation standards.",
        "Hardware": "Physical compute resources or chips."
    }
}

VALID_ENTITY_TYPES = set(CONFIG["ENTITY_DEFINITIONS"].keys())

# ==============================================================================
# HELPERS
# ==============================================================================
def load_ontology(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ontology file not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("relationships", {})

def safe_save_json(path: str, payload):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, path)

def accumulate_usage(usage_bucket: dict, response):
    usage = getattr(response, "usage", None)
    if usage is not None:
        usage_bucket["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        usage_bucket["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        usage_bucket["calls"] += 1

# ==============================================================================
# STAGE 1: NER (Exact prompt & T=0.1 from 2_ner_openai_research.py)
# ==============================================================================
def build_ner_batch_prompt(batch_papers: dict) -> str:
    definitions = "\n".join([f"- {k}: {v}" for k, v in CONFIG["ENTITY_DEFINITIONS"].items()])
    abstracts_text = "".join([
        f"--- PAPER ID: {pid} ---\n{p_data['abstract_text']}\n\n"
        for pid, p_data in batch_papers.items()
    ])
    return f"""
    You are an expert AI researcher performing NER.
    Extract all scientific entities from the batch of abstracts below and classify them into these specific types:

    {definitions}

    Rules:
    1. Extract the EXACT text span as it appears in the abstract.
    2. Do not infer entities that are not explicitly written.
    3. Ensure every Paper ID provided below is included in your JSON response.

    ABSTRACTS:
    {abstracts_text}
    """

async def run_ner_batch(client, batch, semaphore, ner_results, usage_bucket):
    async with semaphore:
        current_batch = dict(batch)
        for attempt in range(5):
            try:
                response = await client.beta.chat.completions.parse(
                    model=CONFIG["MODEL_NAME"],
                    messages=[{"role": "user", "content": build_ner_batch_prompt(current_batch)}],
                    response_format=BatchNERResult,
                    temperature=0.1
                )
                accumulate_usage(usage_bucket, response)

                result_data = response.choices[0].message.parsed
                if result_data is None:
                    raise ValueError("Parsed NER result is None (refusal or truncation).")

                returned_pids = set()
                for paper_result in result_data.results:
                    pid = str(paper_result.paper_id)
                    if pid in current_batch:
                        returned_pids.add(pid)
                        seen = set()
                        clean_ents = []
                        for ent in paper_result.entities:
                            name = str(ent.name).strip()
                            etype = str(ent.type).strip()
                            if name and etype in VALID_ENTITY_TYPES and name.lower() not in seen:
                                seen.add(name.lower())
                                clean_ents.append({"name": name, "type": etype})

                        ner_results[pid] = {
                            "paper_id": pid,
                            "abstract_text": current_batch[pid]["abstract_text"],
                            "entities": clean_ents
                        }

                missing = [pid for pid in current_batch if pid not in returned_pids]
                if missing and attempt < 4:
                    current_batch = {pid: current_batch[pid] for pid in missing}
                    await asyncio.sleep(1.5)
                    continue
                for pid in missing:
                    ner_results[pid] = {
                        "paper_id": pid,
                        "abstract_text": current_batch[pid]["abstract_text"],
                        "entities": []
                    }
                return

            except openai.RateLimitError as e:
                if attempt == 4:
                    print(f"\n⚠️ OpenAI NER rate-limited after 5 attempts: {e}")
                else:
                    await asyncio.sleep(2 ** (attempt + 1))
            except Exception as e:
                err = str(e).lower()
                if "insufficient_quota" in err:
                    raise RuntimeError("OpenAI quota depleted. Please check billing.") from e
                if attempt == 4:
                    print(f"\n⚠️ OpenAI NER batch failed after 5 attempts: {e}")
                    for pid in current_batch:
                        if pid not in ner_results:
                            ner_results[pid] = {
                                "paper_id": pid,
                                "abstract_text": current_batch[pid]["abstract_text"],
                                "entities": []
                            }
                else:
                    await asyncio.sleep(2 ** attempt)

# ==============================================================================
# STAGE 2: RE (Exact prompt & T=0.0 from 4_rel_openai.py + confidence score)
# ==============================================================================
def build_re_prompt(abstract: str, entities: list, ontology: dict) -> str:
    rel_defs = "\n".join([f"- {k}: {v['definition']}" for k, v in ontology.items()])
    ent_list = [f"{e['name']} ({e['type']})" for e in entities]

    return f"""You are a meticulous expert in scientific information extraction.
Extract relationships between named entities from the abstract below.

Instructions:
1. Extract relationships as triples (subject, relationship, object).
2. The 'subject' and 'object' MUST EXACTLY match the name of one of the provided entities.
3. Classify each relationship into ONE of the canonical types provided below.
4. Only extract explicit, positive relationships.
5. Assign a confidence score between 0.0 and 1.0 reflecting how explicitly and unambiguously the abstract supports each triple.

Canonical Relationship Types:
{rel_defs}

Entities Available:
{json.dumps(ent_list, indent=2)}

Abstract:
{abstract}"""

async def run_re_paper(client, pid, paper_data, ontology, semaphore, re_results, usage_bucket):
    abstract = paper_data.get("abstract_text", "")
    entities = paper_data.get("entities", [])

    if not abstract or len(entities) < 2:
        re_results[pid] = {**paper_data, "relationships": []}
        return

    async with semaphore:
        for attempt in range(5):
            try:
                response = await client.beta.chat.completions.parse(
                    model=CONFIG["MODEL_NAME"],
                    messages=[{"role": "user", "content": build_re_prompt(abstract, entities, ontology)}],
                    response_format=RelationExtractionResult,
                    temperature=0.0
                )
                accumulate_usage(usage_bucket, response)

                result_data = response.choices[0].message.parsed
                if result_data is None:
                    raise ValueError("Parsed RE result is None (refusal or truncation).")

                cleaned_rels = []
                for rel in result_data.relationships:
                    conf = round(max(0.0, min(1.0, float(rel.confidence))), 4)
                    cleaned_rels.append({
                        "subject": str(rel.subject).strip(),
                        "relationship": str(rel.relationship).strip(),
                        "object": str(rel.object).strip(),
                        "confidence": conf
                    })

                re_results[pid] = {**paper_data, "relationships": cleaned_rels}
                return

            except openai.RateLimitError as e:
                if attempt == 4:
                    print(f"\n⚠️ OpenAI RE rate-limited on {pid} after 5 attempts: {e}")
                    re_results[pid] = {**paper_data, "relationships": []}
                else:
                    await asyncio.sleep(2 ** (attempt + 1))
            except Exception as e:
                err = str(e).lower()
                if "insufficient_quota" in err:
                    raise RuntimeError("OpenAI quota depleted. Please check billing.") from e
                if attempt == 4:
                    print(f"\n⚠️ OpenAI RE failed on {pid} after 5 attempts: {e}")
                    re_results[pid] = {**paper_data, "relationships": []}
                else:
                    await asyncio.sleep(2 ** attempt)

# ==============================================================================
# EXPORT & SUMMARY
# ==============================================================================
def export_triples(re_results: dict, valid_predicates: set):
    raw_triples = []
    schema_triples = []
    conf07_triples = []

    for pid, pdata in re_results.items():
        abstract = pdata.get("abstract_text", "")
        ent_type_map = {
            e["name"].strip().lower(): e["type"]
            for e in pdata.get("entities", [])
            if e.get("name")
        }

        for rel in pdata.get("relationships", []):
            sub = rel["subject"]
            pred = rel["relationship"].upper()
            obj = rel["object"]
            conf = rel["confidence"]

            if not sub or not pred or not obj:
                continue

            record = {
                "paper_id": pid,
                "abstract_text": abstract,
                "subject": sub,
                "subject_type": ent_type_map.get(sub.lower(), "Unknown"),
                "predicate": pred,
                "object": obj,
                "object_type": ent_type_map.get(obj.lower(), "Unknown"),
                "confidence": conf,
                "source": "openai-v2-two-stage"
            }
            raw_triples.append(record)

            if pred in valid_predicates:
                schema_triples.append({**record, "source": "openai-v2-two-stage-schema"})
                if conf >= CONFIG["CONFIDENCE_THRESHOLD"]:
                    conf07_triples.append({**record, "source": "openai-v2-two-stage-conf07"})

    safe_save_json(CONFIG["EXPORT_RAW"], raw_triples)
    safe_save_json(CONFIG["EXPORT_SCHEMA"], schema_triples)
    safe_save_json(CONFIG["EXPORT_CONF07"], conf07_triples)

    thresholds = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    thresh_counts = {
        str(th): sum(1 for t in schema_triples if t["confidence"] >= th)
        for th in thresholds
    }

    halluc_count = len(raw_triples) - len(schema_triples)
    print("\n" + "=" * 70)
    print("TWO-STAGE GPT-4o MINI EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Papers processed:                 {len(re_results)}")
    print(f"Raw triples extracted:            {len(raw_triples)}")
    print(f"Out-of-schema predicates:         {halluc_count} ({(halluc_count / len(raw_triples) * 100) if raw_triples else 0:.2f}%)")
    print(f"Schema-valid triples:             {len(schema_triples)}")
    print(f"Schema-valid & conf >= 0.70:      {len(conf07_triples)}")
    print("Schema-valid triples by confidence cutoff:")
    for th, cnt in thresh_counts.items():
        print(f"  conf >= {th}: {cnt}")
    print("=" * 70)

    return {
        "papers_processed": len(re_results),
        "raw_triples": len(raw_triples),
        "out_of_schema_predicates": halluc_count,
        "schema_valid_triples": len(schema_triples),
        "conf_threshold_counts": thresh_counts
    }

# ==============================================================================
# MAIN
# ==============================================================================
async def main():
    load_dotenv()
    os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not found in environment.")
        return

    client = AsyncOpenAI(api_key=api_key)
    ontology = load_ontology(CONFIG["ONTOLOGY_FILE"])
    valid_predicates = set(ontology.keys())

    df_pipeline = pd.read_json(CONFIG["INPUT_FILE"])
    unique_df = df_pipeline[["paper_id", "abstract_text"]].drop_duplicates(subset=["paper_id"])
    papers = {
        str(row["paper_id"]): {
            "paper_id": str(row["paper_id"]),
            "abstract_text": str(row["abstract_text"])
        }
        for _, row in unique_df.iterrows()
    }
    print(f"--> Loaded {len(papers)} unique evaluation abstracts from {CONFIG['INPUT_FILE']}")

    # -------------------------
    # STAGE 1: NER
    # -------------------------
    ner_results = {}
    if os.path.exists(CONFIG["STAGE1_NER_FILE"]):
        with open(CONFIG["STAGE1_NER_FILE"], "r", encoding="utf-8") as f:
            ner_results = json.load(f)
        print(f"--> Resuming Stage 1 NER: {len(ner_results)}/{len(papers)} already done.")

    ner_todo = {pid: p for pid, p in papers.items() if pid not in ner_results}
    ner_usage = {"prompt_tokens": 0, "output_tokens": 0, "calls": 0}
    t0 = time.time()

    if ner_todo:
        items = list(ner_todo.items())
        batches = [
            dict(items[i:i + CONFIG["NER_BATCH_SIZE"]])
            for i in range(0, len(items), CONFIG["NER_BATCH_SIZE"])
        ]
        semaphore = asyncio.Semaphore(CONFIG["NER_CONCURRENCY_LIMIT"])
        tasks = [
            run_ner_batch(client, batch, semaphore, ner_results, ner_usage)
            for batch in batches
        ]

        done_batches = 0
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Stage 1: OpenAI NER"):
            await coro
            done_batches += 1
            if done_batches % 5 == 0:
                safe_save_json(CONFIG["STAGE1_NER_FILE"], ner_results)

        safe_save_json(CONFIG["STAGE1_NER_FILE"], ner_results)

    ner_elapsed = round(time.time() - t0, 2)
    total_entities = sum(len(p.get("entities", [])) for p in ner_results.values())
    print(f"✅ Stage 1 NER complete: {len(ner_results)} papers, {total_entities} entities ({ner_elapsed}s)")

    # -------------------------
    # STAGE 2: RE
    # -------------------------
    re_results = {}
    if os.path.exists(CONFIG["STAGE2_RE_FILE"]):
        with open(CONFIG["STAGE2_RE_FILE"], "r", encoding="utf-8") as f:
            re_results = json.load(f)
        print(f"--> Resuming Stage 2 RE: {len(re_results)}/{len(ner_results)} already done.")

    re_todo = {pid: p for pid, p in ner_results.items() if pid not in re_results}
    re_usage = {"prompt_tokens": 0, "output_tokens": 0, "calls": 0}
    t1 = time.time()

    if re_todo:
        semaphore = asyncio.Semaphore(CONFIG["RE_CONCURRENCY_LIMIT"])
        tasks = [
            run_re_paper(client, pid, pdata, ontology, semaphore, re_results, re_usage)
            for pid, pdata in re_todo.items()
        ]

        done_papers = 0
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Stage 2: OpenAI RE"):
            await coro
            done_papers += 1
            if done_papers % CONFIG["SAVE_INTERVAL"] == 0:
                safe_save_json(CONFIG["STAGE2_RE_FILE"], re_results)

        safe_save_json(CONFIG["STAGE2_RE_FILE"], re_results)

    re_elapsed = round(time.time() - t1, 2)
    print(f"✅ Stage 2 RE complete: {len(re_results)} papers ({re_elapsed}s)")

    # -------------------------
    # EXPORT & SAVE STATS
    # -------------------------
    summary = export_triples(re_results, valid_predicates)
    stats = {
        "model": CONFIG["MODEL_NAME"],
        "stage1_ner_seconds": ner_elapsed,
        "stage1_ner_entities": total_entities,
        "stage1_ner_usage": ner_usage,
        "stage2_re_seconds": re_elapsed,
        "stage2_re_usage": re_usage,
        "summary": summary
    }
    safe_save_json(CONFIG["STATS_FILE"], stats)
    print(f"✅ Saved stats to {CONFIG['STATS_FILE']}")

if __name__ == "__main__":
    asyncio.run(main())

