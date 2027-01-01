# -*- coding: utf-8 -*-
# 11_2_judge_two_stage.py
"""
Runs the three LLM judges (DeepSeek-V3, Gemini-2.5 Flash, GPT-4o mini) on the
two-stage extraction outputs in ./eval_two_stage/, using identical grading
instructions and temperature=0.0 as 11_1_*_judge*.py while:
  - Keeping ./eval/ completely untouched (read-only cache reuse)
  - Using short chunk-local IDs (T0, T1, ...) to prevent JSON escape/control-char errors
  - Tolerating minor JSON escaping issues from DeepSeek
  - Marking failed chunks so resume retries them automatically
  - Supporting --repair-suspect to re-grade only silently failed chunks in existing outputs
"""

import os
import re
import json
import time
import asyncio
import argparse
import openai
from tqdm import tqdm
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

# ==============================================================================
# PYDANTIC SCHEMA
# ==============================================================================
class TripleScore(BaseModel):
    signature_id: str
    is_correct: int

class BatchEvaluation(BaseModel):
    evaluations: list[TripleScore]

BATCH_SCHEMA_JSON = json.dumps(BatchEvaluation.model_json_schema(), indent=2)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
RAW_TWO_STAGE_FILES = [
    "./eval_two_stage/gemini_v2_two_stage_raw.json",
    "./eval_two_stage/deepseek_v2_two_stage_raw.json",
    "./eval_two_stage/openai_v2_two_stage_raw.json",
]

JUDGE_CONFIGS = {
    "deepseek": {
        "existing_cache": "./eval/deepseek_judge_results.json",
        "output_file": "./eval_two_stage/deepseek_judge_results.json",
        "model_name": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "concurrency": 10,
    },
    "gemini": {
        "existing_cache": "./eval/gemini_judge_results.json",
        "output_file": "./eval_two_stage/gemini_judge_results.json",
        "model_name": "gemini-2.5-flash",
        "concurrency": 10,
    },
    "openai": {
        "existing_cache": "./eval/openai_judge_results.json",
        "output_file": "./eval_two_stage/openai_judge_results.json",
        "model_name": "gpt-4o-mini",
        "concurrency": 6,
    },
}

MAX_TRIPLES_PER_CALL = 30
SAVE_INTERVAL = 25

# ==============================================================================
# HELPERS
# ==============================================================================
def make_raw_sig(item: dict) -> str:
    return f"{item.get('paper_id')}|{item.get('subject')}|{item.get('predicate')}|{item.get('object')}"

def make_norm_sig(item: dict) -> str:
    pid = str(item.get("paper_id", "")).strip()
    sub = str(item.get("subject", "")).strip().lower()
    pred = str(item.get("predicate", "")).strip().upper()
    obj = str(item.get("object", "")).strip().lower()
    return f"{pid}|{sub}|{pred}|{obj}"

def norm_sig_str(sig: str) -> str:
    parts = str(sig).split("|")
    if len(parts) == 4:
        return f"{parts[0].strip()}|{parts[1].strip().lower()}|{parts[2].strip().upper()}|{parts[3].strip().lower()}"
    return str(sig).strip().lower()

def safe_save_json(path: str, payload):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)

def clean_for_prompt(text: str) -> str:
    """Removes ASCII control chars that break JSON responses."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or "")).strip()

def parse_json_tolerant(raw_text: str) -> dict:
    """Extracts JSON, tolerates raw control chars, and escapes invalid backslashes."""
    text = raw_text.strip()
    match = re.search(r"`{3}(?:json)?\s*(\{.*\})\s*`{3}", text, re.DOTALL)
    if match:
        text = match.group(1).strip()
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            text = text[start:end + 1]

    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        # Repair invalid JSON backslash escapes (e.g., \alpha -> \\alpha)
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        # Strip stray control characters other than \n, \r, \t
        repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", repaired)
        return json.loads(repaired, strict=False)

def format_triples_block(triples: list) -> tuple[str, dict]:
    """Formats triples using safe short IDs (T0, T1, ...) and returns id->triple map."""
    lines = []
    short_id_map = {}
    for idx, t in enumerate(triples):
        short_id = f"T{idx}"
        short_id_map[short_id] = t
        sub_type = clean_for_prompt(t.get("subject_type", "Unknown"))
        sub = clean_for_prompt(t.get("subject", ""))
        pred = clean_for_prompt(t.get("predicate", ""))
        obj_type = clean_for_prompt(t.get("object_type", "Unknown"))
        obj = clean_for_prompt(t.get("object", ""))
        lines.append(f"ID: {short_id} | Triple: [{sub_type}] {sub} --({pred})--> [{obj_type}] {obj}")
    return "\n".join(lines), short_id_map

def map_scores_to_triples(triples_to_grade: list, eval_items: list) -> list:
    score_by_short_id = {}
    for ev in eval_items:
        sid = str(ev["signature_id"] if isinstance(ev, dict) else ev.signature_id).strip()
        val = ev["is_correct"] if isinstance(ev, dict) else ev.is_correct
        score_by_short_id[sid] = 1 if int(val) == 1 else 0

    graded = []
    for idx, t in enumerate(triples_to_grade):
        short_id = f"T{idx}"
        score = score_by_short_id.get(short_id, 0)
        graded.append({**t, "judge_score": score, "from_cache": False, "judge_failed": False})
    return graded

def identify_suspect_indices(saved_results: list) -> set[int]:
    """
    Identifies likely failed chunks from an earlier run (before judge_failed existed):
      1. Any record explicitly marked judge_failed == True
      2. Any non-cached record belonging to a contiguous run of >= 4 zeros for the same paper_id
      3. Any non-cached record in a paper where ALL >= 2 non-cached triples scored 0
      4. Any non-cached zero-scored triple containing a backslash or control char
    """
    suspect = set()

    # Rule 1 & 4
    paper_noncache_indices = {}
    for idx, item in enumerate(saved_results):
        if item.get("judge_failed"):
            suspect.add(idx)
            continue
        if item.get("from_cache"):
            continue

        pid = str(item.get("paper_id", ""))
        paper_noncache_indices.setdefault(pid, []).append(idx)

        sig = str(item.get("signature_id", ""))
        if item.get("judge_score", 0) == 0 and (
            "\\" in sig or re.search(r"[\x00-\x1f]", sig)
        ):
            suspect.add(idx)

    # Rule 3: papers where all >= 2 non-cached triples got 0
    for pid, idxs in paper_noncache_indices.items():
        if len(idxs) >= 2 and all(saved_results[i].get("judge_score", 0) == 0 for i in idxs):
            suspect.update(idxs)

    # Rule 2: contiguous run of >= 4 non-cached zeros for the same paper_id (failed sub-chunk)
    run = []
    run_pid = None
    for idx, item in enumerate(saved_results):
        if not item.get("from_cache") and item.get("judge_score", 0) == 0:
            pid = str(item.get("paper_id", ""))
            if pid == run_pid:
                run.append(idx)
            else:
                if len(run) >= 4:
                    suspect.update(run)
                run = [idx]
                run_pid = pid
        else:
            if len(run) >= 4:
                suspect.update(run)
            run = []
            run_pid = None
    if len(run) >= 4:
        suspect.update(run)

    return suspect

# ==============================================================================
# JUDGE WORKERS (Identical grading instructions & T=0.0 as 11_1_*_judge*.py)
# ==============================================================================
async def judge_chunk_deepseek(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    triples_block, _ = format_triples_block(triples)
    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.
You MUST respond strictly matching this JSON schema:
{BATCH_SCHEMA_JSON}

Abstract: {clean_for_prompt(abstract)}
Triples:
{triples_block}"""

    async with semaphore:
        for attempt in range(4):
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=4096,
                )
                choice = response.choices[0]
                content = choice.message.content
                if not content or not content.strip():
                    raise ValueError("Empty response from DeepSeek.")
                if choice.finish_reason == "length":
                    raise ValueError("Truncated response from DeepSeek (finish_reason=length).")
                parsed_dict = parse_json_tolerant(content)
                result_data = BatchEvaluation.model_validate(parsed_dict)
                return map_scores_to_triples(triples, result_data.evaluations)
            except Exception as e:
                if "insufficient balance" in str(e).lower() or "402" in str(e).lower():
                    raise RuntimeError("DeepSeek balance depleted.") from e
                if attempt == 3:
                    print(f"\n⚠️ DeepSeek judge failed chunk after 4 attempts: {e}")
                    return [{**t, "judge_score": 0, "from_cache": False, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

async def judge_chunk_gemini(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    from google.genai import types

    triples_block, _ = format_triples_block(triples)
    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.
Abstract: {clean_for_prompt(abstract)}
Triples:
{triples_block}"""

    async with semaphore:
        for attempt in range(4):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchEvaluation,
                        temperature=0.0,
                    ),
                )
                result_data = parse_json_tolerant(response.text)
                return map_scores_to_triples(triples, result_data.get("evaluations", []))
            except Exception as e:
                if "prepayment credits are depleted" in str(e).lower():
                    raise RuntimeError("Gemini billing depleted.") from e
                if attempt == 3:
                    print(f"\n⚠️ Gemini judge failed chunk after 4 attempts: {e}")
                    return [{**t, "judge_score": 0, "from_cache": False, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

async def judge_chunk_openai(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    triples_block, _ = format_triples_block(triples)
    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.

Abstract: {clean_for_prompt(abstract)}
Triples:
{triples_block}"""

    async with semaphore:
        for attempt in range(4):
            try:
                response = await client.beta.chat.completions.parse(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=BatchEvaluation,
                    temperature=0.0,
                )
                result_data = response.choices[0].message.parsed
                if result_data is None:
                    raise ValueError("Parsed OpenAI judge result is None.")
                return map_scores_to_triples(triples, result_data.evaluations)
            except openai.RateLimitError as e:
                if attempt == 3:
                    print(f"\n⚠️ OpenAI judge rate-limited after 4 attempts: {e}")
                    return [{**t, "judge_score": 0, "from_cache": False, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** (attempt + 1))
            except Exception as e:
                if "insufficient_quota" in str(e).lower():
                    raise RuntimeError("OpenAI quota depleted.") from e
                if attempt == 3:
                    print(f"\n⚠️ OpenAI judge failed chunk after 4 attempts: {e}")
                    return [{**t, "judge_score": 0, "from_cache": False, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

# ==============================================================================
# MAIN JUDGE RUNNER
# ==============================================================================
async def run_judge(judge_name: str, repair_suspect: bool = False):
    cfg = JUDGE_CONFIGS[judge_name]
    print(f"\n{'=' * 70}")
    print(f"RUNNING TWO-STAGE JUDGE: {judge_name.upper()} ({cfg['model_name']})")
    print(f"{'=' * 70}")

    # 1. Load existing ./eval/ judge results (READ-ONLY) for zero-cost cache reuse
    existing_exact_cache = {}
    existing_norm_cache = {}
    if os.path.exists(cfg["existing_cache"]):
        with open(cfg["existing_cache"], "r", encoding="utf-8") as f:
            for item in json.load(f):
                sig = item.get("signature_id")
                score = item.get("judge_score", 0)
                if sig:
                    existing_exact_cache[sig] = score
                    existing_norm_cache[norm_sig_str(sig)] = score
        print(f"--> Loaded {len(existing_exact_cache)} cached scores from {cfg['existing_cache']} (read-only)")

    # 2. Load any previously saved two-stage judge checkpoint
    saved_results = []
    if os.path.exists(cfg["output_file"]):
        try:
            with open(cfg["output_file"], "r", encoding="utf-8") as f:
                saved_results = json.load(f)
            print(f"--> Loaded {len(saved_results)} existing records from {cfg['output_file']}")
        except json.JSONDecodeError:
            print("--> Existing two-stage judge file corrupted/empty. Starting fresh.")

    # Drop explicitly failed records (and optionally suspect zero-runs from prior script)
    if saved_results:
        if repair_suspect:
            drop_idxs = identify_suspect_indices(saved_results)
            print(f"--> Repair mode: re-queueing {len(drop_idxs)} suspect/failed triples for clean re-judging.")
        else:
            drop_idxs = {i for i, item in enumerate(saved_results) if item.get("judge_failed")}
            if drop_idxs:
                print(f"--> Dropping {len(drop_idxs)} previously failed triples to retry.")

        if drop_idxs:
            saved_results = [item for i, item in enumerate(saved_results) if i not in drop_idxs]
            safe_save_json(cfg["output_file"], saved_results)

    already_saved_norm = {
        item.get("norm_signature_id") or norm_sig_str(item.get("signature_id", ""))
        for item in saved_results
        if item.get("signature_id") or item.get("norm_signature_id")
    }

    # 3. Collect unique triples across the three *_v2_two_stage_raw.json files
    unique_to_grade = {}
    cache_hits = []

    for filepath in RAW_TWO_STAGE_FILES:
        if not os.path.exists(filepath):
            print(f"⚠️ File not found (skipping): {filepath}")
            continue
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            if not isinstance(item, dict) or not item.get("paper_id"):
                continue
            raw_sig = make_raw_sig(item)
            norm_sig = make_norm_sig(item)

            if norm_sig in already_saved_norm or norm_sig in unique_to_grade:
                continue

            enriched = {
                **item,
                "signature_id": raw_sig,
                "norm_signature_id": norm_sig,
            }

            if raw_sig in existing_exact_cache:
                cache_hits.append({**enriched, "judge_score": existing_exact_cache[raw_sig], "from_cache": True, "judge_failed": False})
                already_saved_norm.add(norm_sig)
            elif norm_sig in existing_norm_cache:
                cache_hits.append({**enriched, "judge_score": existing_norm_cache[norm_sig], "from_cache": True, "judge_failed": False})
                already_saved_norm.add(norm_sig)
            else:
                unique_to_grade[norm_sig] = enriched

    if cache_hits:
        saved_results.extend(cache_hits)
        safe_save_json(cfg["output_file"], saved_results)

    print(f"--> Reused from existing ./eval/ cache: {len(cache_hits)} triples ($0)")
    print(f"--> NEW unique triples to grade via API: {len(unique_to_grade)}")

    if not unique_to_grade:
        print(f"✅ All two-stage triples already cleanly judged for {judge_name}!")
        return

    # 4. Group by paper_id and chunk to <= MAX_TRIPLES_PER_CALL
    papers_dict = {}
    for triple in unique_to_grade.values():
        pid = str(triple["paper_id"])
        if pid not in papers_dict:
            papers_dict[pid] = {"abstract_text": triple.get("abstract_text", ""), "triples": []}
        papers_dict[pid]["triples"].append(triple)

    chunks = []
    for pid, pdata in papers_dict.items():
        t_list = pdata["triples"]
        for i in range(0, len(t_list), MAX_TRIPLES_PER_CALL):
            chunks.append((pid, pdata["abstract_text"], t_list[i:i + MAX_TRIPLES_PER_CALL]))

    print(f"--> Grading {len(chunks)} paper chunks across {len(papers_dict)} papers...")

    # 5. Initialize client
    if judge_name == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not found.")
        client = AsyncOpenAI(api_key=api_key, base_url=cfg["base_url"])
        worker = judge_chunk_deepseek
    elif judge_name == "gemini":
        from google import genai
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not found.")
        client = genai.Client(api_key=api_key)
        worker = judge_chunk_gemini
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not found.")
        client = AsyncOpenAI(api_key=api_key)
        worker = judge_chunk_openai

    semaphore = asyncio.Semaphore(cfg["concurrency"])
    tasks = [
        worker(client, abstract, t_chunk, semaphore, cfg["model_name"])
        for _, abstract, t_chunk in chunks
    ]

    t0 = time.time()
    done_chunks = 0
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Judging ({judge_name})"):
        chunk_res = await coro
        saved_results.extend(chunk_res)
        done_chunks += 1
        if done_chunks % SAVE_INTERVAL == 0:
            safe_save_json(cfg["output_file"], saved_results)

    safe_save_json(cfg["output_file"], saved_results)
    elapsed = round(time.time() - t0, 2)
    positives = sum(1 for r in saved_results if r.get("judge_score") == 1)
    failed_n = sum(1 for r in saved_results if r.get("judge_failed"))
    print(f"✅ Finished {judge_name} judge in {elapsed}s: {len(saved_results)} total triples ({positives} approved, {failed_n} failed) -> {cfg['output_file']}")

async def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Judge two-stage LLM extractions.")
    parser.add_argument("--judge", choices=["deepseek", "gemini", "openai", "all"], default="all")
    parser.add_argument("--repair-suspect", action="store_true", help="Re-grade likely failed chunks from an earlier run.")
    args = parser.parse_args()

    judges = ["deepseek", "gemini", "openai"] if args.judge == "all" else [args.judge]
    for j in judges:
        await run_judge(j, repair_suspect=args.repair_suspect)

if __name__ == "__main__":
    asyncio.run(main())

