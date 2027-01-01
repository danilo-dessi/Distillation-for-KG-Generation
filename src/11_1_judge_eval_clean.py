# -*- coding: utf-8 -*-
# 11_1_judge_eval_clean.py
"""
Clean replacement for 11_1_deepseek_judge_2.py, 11_1_gemini_judge_3.py, and
11_1_gpt4o_judge.py. Grades all extraction files in ./eval/ with:
  - Case-insensitive normalized deduplication (saves API cost & prevents case bugs)
  - <= 30 triples per API call (prevents truncation)
  - Short chunk-local IDs (T0, T1, ...) + tolerant JSON parsing
  - Explicit judge_failed tracking so retries resume cleanly
"""

import os
import re
import glob
import json
import time
import asyncio
import argparse
import openai
from tqdm import tqdm
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

class TripleScore(BaseModel):
    signature_id: str
    is_correct: int

class BatchEvaluation(BaseModel):
    evaluations: list[TripleScore]

BATCH_SCHEMA_JSON = json.dumps(BatchEvaluation.model_json_schema(), indent=2)

DATA_DIR = "./eval"
MAX_TRIPLES_PER_CALL = 30
SAVE_INTERVAL = 25

JUDGE_CONFIGS = {
    "deepseek": {
        "output_file": "./eval/deepseek_judge_results.json",
        "model_name": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "concurrency": 10,
    },
    "gemini": {
        "output_file": "./eval/gemini_judge_results.json",
        "model_name": "gemini-2.5-flash",
        "concurrency": 10,
    },
    "openai": {
        "output_file": "./eval/openai_judge_results.json",
        "model_name": "gpt-4o-mini",
        "concurrency": 6,
    },
}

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
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or "")).strip()

def parse_json_tolerant(raw_text: str) -> dict:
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
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
        repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", repaired)
        return json.loads(repaired, strict=False)

def format_triples_block(triples: list) -> str:
    lines = []
    for idx, t in enumerate(triples):
        sub_type = clean_for_prompt(t.get("subject_type", "Unknown"))
        sub = clean_for_prompt(t.get("subject", ""))
        pred = clean_for_prompt(t.get("predicate", ""))
        obj_type = clean_for_prompt(t.get("object_type", "Unknown"))
        obj = clean_for_prompt(t.get("object", ""))
        lines.append(f"ID: T{idx} | Triple: [{sub_type}] {sub} --({pred})--> [{obj_type}] {obj}")
    return "\n".join(lines)

def map_scores_to_triples(triples_to_grade: list, eval_items: list) -> list:
    score_by_short_id = {}
    for ev in eval_items:
        sid = str(ev["signature_id"] if isinstance(ev, dict) else ev.signature_id).strip()
        val = ev["is_correct"] if isinstance(ev, dict) else ev.is_correct
        score_by_short_id[sid] = 1 if int(val) == 1 else 0

    return [
        {**t, "judge_score": score_by_short_id.get(f"T{idx}", 0), "judge_failed": False}
        for idx, t in enumerate(triples_to_grade)
    ]

async def judge_chunk_deepseek(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.
You MUST respond strictly matching this JSON schema:
{BATCH_SCHEMA_JSON}

Abstract: {clean_for_prompt(abstract)}
Triples:
{format_triples_block(triples)}"""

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
                result_data = BatchEvaluation.model_validate(parse_json_tolerant(content))
                return map_scores_to_triples(triples, result_data.evaluations)
            except Exception as e:
                if "insufficient balance" in str(e).lower() or "402" in str(e).lower():
                    raise RuntimeError("DeepSeek balance depleted.") from e
                if attempt == 3:
                    print(f"\n⚠️ DeepSeek judge failed chunk: {e}")
                    return [{**t, "judge_score": 0, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

async def judge_chunk_gemini(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    from google.genai import types

    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.
Abstract: {clean_for_prompt(abstract)}
Triples:
{format_triples_block(triples)}"""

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
                    print(f"\n⚠️ Gemini judge failed chunk: {e}")
                    return [{**t, "judge_score": 0, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

async def judge_chunk_openai(client, abstract: str, triples: list, semaphore, model_name: str) -> list:
    prompt = f"""You are an impartial evaluator grading Knowledge Graph extractions.
Read the abstract. Evaluate every Triple. Return 1 if perfectly correct, 0 if hallucinated/wrong.
Use the exact short ID (e.g., T0, T1, ...) as signature_id in your response.

Abstract: {clean_for_prompt(abstract)}
Triples:
{format_triples_block(triples)}"""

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
                    print(f"\n⚠️ OpenAI judge rate-limited: {e}")
                    return [{**t, "judge_score": 0, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** (attempt + 1))
            except Exception as e:
                if "insufficient_quota" in str(e).lower():
                    raise RuntimeError("OpenAI quota depleted.") from e
                if attempt == 3:
                    print(f"\n⚠️ OpenAI judge failed chunk: {e}")
                    return [{**t, "judge_score": 0, "judge_failed": True} for t in triples]
                await asyncio.sleep(2 ** attempt)

async def run_judge(judge_name: str):
    cfg = JUDGE_CONFIGS[judge_name]
    print(f"\n{'=' * 70}")
    print(f"RUNNING CLEAN ./eval/ JUDGE: {judge_name.upper()} ({cfg['model_name']})")
    print(f"{'=' * 70}")

    # Load existing checkpoint and drop any previously failed items for automatic retry
    saved_results = []
    if os.path.exists(cfg["output_file"]):
        try:
            with open(cfg["output_file"], "r", encoding="utf-8") as f:
                saved_results = json.load(f)
            before = len(saved_results)
            saved_results = [x for x in saved_results if not x.get("judge_failed")]
            if len(saved_results) < before:
                print(f"--> Dropping {before - len(saved_results)} previously failed triples to retry.")
                safe_save_json(cfg["output_file"], saved_results)
        except json.JSONDecodeError:
            saved_results = []

    already_done = {
        item.get("norm_signature_id") or norm_sig_str(item.get("signature_id", ""))
        for item in saved_results
    }
    print(f"--> Already cleanly graded: {len(already_done)} unique normalized triples")

    json_files = sorted([
        f for f in glob.glob(f"{DATA_DIR}/*.json")
        if "judge" not in os.path.basename(f).lower()
    ])

    unique_to_grade = {}
    for filepath in json_files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict) or not item.get("paper_id"):
                continue
            norm_sig = make_norm_sig(item)
            if norm_sig in already_done or norm_sig in unique_to_grade:
                continue
            unique_to_grade[norm_sig] = {
                **item,
                "signature_id": make_raw_sig(item),
                "norm_signature_id": norm_sig,
            }

    print(f"--> NEW unique normalized triples to grade: {len(unique_to_grade)}")
    if not unique_to_grade:
        print(f"✅ All ./eval/ triples cleanly judged for {judge_name}!")
        return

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

    print(f"--> Grading {len(chunks)} chunks across {len(papers_dict)} papers...")

    if judge_name == "deepseek":
        client = AsyncOpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url=cfg["base_url"])
        worker = judge_chunk_deepseek
    elif judge_name == "gemini":
        from google import genai
        client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        worker = judge_chunk_gemini
    else:
        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        worker = judge_chunk_openai

    semaphore = asyncio.Semaphore(cfg["concurrency"])
    tasks = [
        worker(client, abstract, t_chunk, semaphore, cfg["model_name"])
        for _, abstract, t_chunk in chunks
    ]

    t0 = time.time()
    done_chunks = 0
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Judging ./eval/ ({judge_name})"):
        saved_results.extend(await coro)
        done_chunks += 1
        if done_chunks % SAVE_INTERVAL == 0:
            safe_save_json(cfg["output_file"], saved_results)

    safe_save_json(cfg["output_file"], saved_results)
    elapsed = round(time.time() - t0, 2)
    positives = sum(1 for r in saved_results if r.get("judge_score") == 1)
    failed_n = sum(1 for r in saved_results if r.get("judge_failed"))
    print(f"✅ Finished {judge_name} in {elapsed}s: {len(saved_results)} triples ({positives} approved, {failed_n} failed)")

async def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["deepseek", "gemini", "openai", "all"], default="all")
    args = parser.parse_args()

    judges = ["deepseek", "gemini", "openai"] if args.judge == "all" else [args.judge]
    for j in judges:
        await run_judge(j)

if __name__ == "__main__":
    asyncio.run(main())

