# -*- coding: utf-8 -*-
# 12_eval_two_stage.py
"""
Evaluates SciDeBERTa-full, original joint zero-shot LLMs (./eval/), and the new
two-stage zero-shot LLMs (./eval_two_stage/) across all three LLM judges
(DeepSeek-V3, GPT-4o mini, Gemini-2.5 Flash), plus a confidence-threshold sweep.

Skips stale 'from_cache' entries in ./eval_two_stage/*_judge_results.json so
overlapping triples pull clean scores directly from the re-run ./eval/ judges.
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from collections import defaultdict

EVAL_DIR = "./eval"
TWO_STAGE_DIR = "./eval_two_stage"

VALID_PREDICATES = {
    "USES", "PRODUCES", "ANALYZES", "INCLUDES", "IS_A", "COMPARES_TO",
    "INFLUENCES", "SHOWS", "IDENTIFIES", "ADDRESSES", "EVALUATED_ON", "ACHIEVES"
}

JUDGES = {
    "deepseek": {
        "orig_judge": f"{EVAL_DIR}/deepseek_judge_results.json",
        "ts_judge": f"{TWO_STAGE_DIR}/deepseek_judge_results.json",
    },
    "openai": {
        "orig_judge": f"{EVAL_DIR}/openai_judge_results.json",
        "ts_judge": f"{TWO_STAGE_DIR}/openai_judge_results.json",
    },
    "gemini": {
        "orig_judge": f"{EVAL_DIR}/gemini_judge_results.json",
        "ts_judge": f"{TWO_STAGE_DIR}/gemini_judge_results.json",
    },
}

TWO_STAGE_MODELS = [
    ("gemini_v2_two_stage", f"{TWO_STAGE_DIR}/gemini_v2_two_stage_raw.json"),
    ("deepseek_v2_two_stage", f"{TWO_STAGE_DIR}/deepseek_v2_two_stage_raw.json"),
    ("openai_v2_two_stage", f"{TWO_STAGE_DIR}/openai_v2_two_stage_raw.json"),
]

CONF_THRESHOLDS = [0.00, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]


def norm_sig(pid, sub, pred, obj) -> str:
    return (
        f"{str(pid).strip()}|"
        f"{str(sub).strip().lower()}|"
        f"{str(pred).strip().upper()}|"
        f"{str(obj).strip().lower()}"
    )


def get_item_norm_sig(item: dict) -> str:
    if item.get("norm_signature_id"):
        return str(item["norm_signature_id"])
    if all(k in item for k in ("paper_id", "subject", "predicate", "object")):
        return norm_sig(
            item["paper_id"], item["subject"], item["predicate"], item["object"]
        )
    sig = str(item.get("signature_id", ""))
    parts = sig.split("|")
    if len(parts) == 4:
        return norm_sig(parts[0], parts[1], parts[2], parts[3])
    return sig.strip().lower()


def load_combined_judge_scores(orig_path: str, ts_path: str) -> dict:
    norm_scores = {}
    skipped_stale = 0

    for is_ts, path in [(False, orig_path), (True, ts_path)]:
        if not os.path.exists(path):
            print(f"⚠️ Missing judge file: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                if not isinstance(item, dict):
                    continue
                # Skip stale entries copied from the old ./eval/ cache;
                # orig_path now supplies clean scores for those overlapping triples.
                if is_ts and item.get("from_cache"):
                    skipped_stale += 1
                    continue
                ns = get_item_norm_sig(item)
                score = int(item.get("judge_score", 0))
                if ns:
                    if ns not in norm_scores or score == 1:
                        norm_scores[ns] = score

    print(f"--> Loaded {len(norm_scores)} combined clean judge scores (skipped {skipped_stale} stale cache copies).")
    return norm_scores


def compute_metrics(source_name: str, extractions: dict, gold_standard: set) -> dict:
    ext_set = {(sig, pred) for sig, pred in extractions.items()}
    global_tp = len(gold_standard.intersection(ext_set))
    global_fp = len(ext_set - gold_standard)
    global_fn = len(gold_standard - ext_set)

    micro_p = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0.0
    micro_r = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    macro_p, macro_r, macro_f1 = [], [], []
    for p in VALID_PREDICATES:
        gold_p = {sig for sig, pr in gold_standard if pr == p}
        ext_p = {sig for sig, pr in extractions.items() if pr == p}
        tp = len(gold_p.intersection(ext_p))
        fp = len(ext_p - gold_p)
        fn = len(gold_p - ext_p)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        macro_p.append(prec)
        macro_r.append(rec)
        macro_f1.append(f1)

    total_ext = len(ext_set)
    halluc_n = sum(1 for pr in extractions.values() if pr not in VALID_PREDICATES)
    halluc_rate = (halluc_n / total_ext) if total_ext > 0 else 0.0

    return {
        "Source": source_name,
        "Mac. Prec": np.mean(macro_p),
        "Mac. Rec": np.mean(macro_r),
        "Mac. F1": np.mean(macro_f1),
        "Mic. Prec": micro_p,
        "Mic. Rec": micro_r,
        "Mic. F1": micro_f1,
        "Extracted": total_ext,
        "TP": global_tp,
        "Halluc. (N)": halluc_n,
        "Halluc. Rate": halluc_rate,
    }


def evaluate_for_judge(judge_name: str, paths: dict):
    print(f"\n{'=' * 115}")
    print(f"EVALUATION REPORT — {judge_name.upper()} JUDGE (ORIGINAL + TWO-STAGE)")
    print(f"{'=' * 115}")

    norm_scores = load_combined_judge_scores(paths["orig_judge"], paths["ts_judge"])

    # 1. Load original extraction files from ./eval/
    orig_files = sorted([
        f for f in glob.glob(f"{EVAL_DIR}/*.json")
        if "judge" not in os.path.basename(f).lower()
    ])

    source_extractions = defaultdict(dict)
    gold_standard = set()

    for filepath in orig_files:
        src = os.path.basename(filepath).replace(".json", "")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict) or not item.get("paper_id"):
                continue
            pred = str(item.get("predicate", "")).strip().upper()
            sig = norm_sig(item.get("paper_id"), item.get("subject", ""), pred, item.get("object", ""))
            source_extractions[src][sig] = pred
            if norm_scores.get(sig, 0) == 1 and pred in VALID_PREDICATES:
                gold_standard.add((sig, pred))

    # 2. Load the 3 two-stage raw files and derive schema / conf07 / sweep variants
    ts_raw_records = {}
    for base_name, filepath in TWO_STAGE_MODELS:
        if not os.path.exists(filepath):
            print(f"⚠️ Missing two-stage file: {filepath}")
            continue
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        ts_raw_records[base_name] = data

        for item in data:
            pred = str(item.get("predicate", "")).strip().upper()
            conf = float(item.get("confidence", 0.0))
            sig = norm_sig(item.get("paper_id"), item.get("subject", ""), pred, item.get("object", ""))

            source_extractions[f"{base_name}_raw"][sig] = pred
            if pred in VALID_PREDICATES:
                source_extractions[f"{base_name}_schema"][sig] = pred
                if conf >= 0.70:
                    source_extractions[f"{base_name}_conf07"][sig] = pred

            if norm_scores.get(sig, 0) == 1 and pred in VALID_PREDICATES:
                gold_standard.add((sig, pred))

    print(f"--> Pooled Gold Standard (Original + Two-Stage): {len(gold_standard)} judge-verified triples\n")

    # 3. Main Summary Table
    rows = [
        compute_metrics(src, exts, gold_standard)
        for src, exts in source_extractions.items()
    ]
    df = pd.DataFrame(rows).sort_values(by="Mic. F1", ascending=False).reset_index(drop=True)

    df_disp = df.copy()
    for col in ["Mac. Prec", "Mac. Rec", "Mac. F1", "Mic. Prec", "Mic. Rec", "Mic. F1", "Halluc. Rate"]:
        df_disp[col] = (df_disp[col] * 100).round(2).astype(str) + "%"

    print(df_disp.to_string(index=False))

    # 4. Confidence Threshold Sweep for Two-Stage Models (Schema-Valid Triples)
    sweep_rows = []
    for base_name, data in ts_raw_records.items():
        for th in CONF_THRESHOLDS:
            exts = {}
            for item in data:
                pred = str(item.get("predicate", "")).strip().upper()
                conf = float(item.get("confidence", 0.0))
                if pred in VALID_PREDICATES and conf >= th:
                    sig = norm_sig(item.get("paper_id"), item.get("subject", ""), pred, item.get("object", ""))
                    exts[sig] = pred
            m = compute_metrics(f"{base_name} (conf>={th:.2f})", exts, gold_standard)
            m["Model"] = base_name
            m["Threshold"] = th
            sweep_rows.append(m)

    df_sweep = pd.DataFrame(sweep_rows)[
        ["Model", "Threshold", "Extracted", "TP", "Mic. Prec", "Mic. Rec", "Mic. F1", "Mac. Prec", "Mac. Rec", "Mac. F1"]
    ]
    df_sweep_disp = df_sweep.copy()
    for col in ["Mic. Prec", "Mic. Rec", "Mic. F1", "Mac. Prec", "Mac. Rec", "Mac. F1"]:
        df_sweep_disp[col] = (df_sweep_disp[col] * 100).round(2).astype(str) + "%"

    print("\n--- CONFIDENCE THRESHOLD SWEEP (TWO-STAGE, SCHEMA-VALID) ---")
    print(df_sweep_disp.to_string(index=False))

    # 5. Save reports to ./eval_two_stage/
    out_csv = f"{TWO_STAGE_DIR}/{judge_name}_two_stage_summary.csv"
    sweep_csv = f"{TWO_STAGE_DIR}/{judge_name}_two_stage_conf_sweep.csv"
    out_txt = f"{TWO_STAGE_DIR}/{judge_name}_two_stage_report.txt"

    df_disp.to_csv(out_csv, index=False)
    df_sweep_disp.to_csv(sweep_csv, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"EVALUATION REPORT — {judge_name.upper()} JUDGE\n")
        f.write(f"Pooled Gold Standard Size: {len(gold_standard)}\n\n")
        f.write(df_disp.to_string(index=False))
        f.write("\n\nCONFIDENCE THRESHOLD SWEEP (TWO-STAGE, SCHEMA-VALID)\n")
        f.write(df_sweep_disp.to_string(index=False) + "\n")

    print(f"\n✅ Saved {out_csv}, {sweep_csv}, and {out_txt}")

def compute_jaccard_matrix_10x10():
    """Computes the judge-independent 10x10 schema-valid Jaccard matrix (Table 10)."""
    model_sources = [
        ("SciDeBERTa-full",       [f"{EVAL_DIR}/pipeline_eval.json"]),
        ("Gemini-2.5 Flash (v1)", [f"{TWO_STAGE_DIR}/gemini_v2_two_stage_raw.json"]),
        ("DeepSeek-V3 (v1)",      [f"{TWO_STAGE_DIR}/deepseek_v2_two_stage_raw.json"]),
        ("GPT-4o mini (v1)",      [f"{TWO_STAGE_DIR}/openai_v2_two_stage_raw.json"]),
        ("Gemini-2.5 Flash (v2)", [f"{EVAL_DIR}/gemini_zero_shot.json", f"{EVAL_DIR}/pipeline_eval_gemini_zero_shot.json"]),
        ("DeepSeek-V3 (v2)",      [f"{EVAL_DIR}/deepseek_zero_shot.json"]),
        ("GPT-4o mini (v2)",      [f"{EVAL_DIR}/openai_zero_shot.json"]),
        ("Gemini-2.5 Flash (v3)", [f"{EVAL_DIR}/gemini_zero_shot_v2.json", f"{EVAL_DIR}/gemini_v2_zero_shot.json"]),
        ("DeepSeek-V3 (v3)",      [f"{EVAL_DIR}/deepseek_v2_zero_shot.json"]),
        ("GPT-4o mini (v3)",      [f"{EVAL_DIR}/openai_v2_zero_shot.json"]),
    ]

    valid_sets = {}
    for label, candidates in model_sources:
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            print(f"⚠️ Skipping {label} in Jaccard matrix (file not found).")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        triples = set()
        for item in data:
            if not isinstance(item, dict) or not item.get("paper_id"):
                continue
            pred = str(item.get("predicate", "")).strip().upper()
            if pred in VALID_PREDICATES:
                sig = norm_sig(item.get("paper_id"), item.get("subject", ""), pred, item.get("object", ""))
                triples.add((sig, pred))
        valid_sets[label] = triples

    labels = list(valid_sets.keys())
    jaccard_df = pd.DataFrame(index=labels, columns=labels, dtype=object)
    for s1 in labels:
        for s2 in labels:
            inter = len(valid_sets[s1] & valid_sets[s2])
            union = len(valid_sets[s1] | valid_sets[s2])
            sim = (inter / union * 100) if union > 0 else 0.0
            jaccard_df.loc[s1, s2] = f"{inter:,} ({sim:.1f}%)"

    os.makedirs(TWO_STAGE_DIR, exist_ok=True)
    out_csv = f"{TWO_STAGE_DIR}/overlap_jaccard_10x10.csv"
    jaccard_df.to_csv(out_csv)

    print(f"\n{'=' * 115}")
    print("PAIRWISE JACCARD SIMILARITY MATRIX (10x10, SCHEMA-VALID, JUDGE-INDEPENDENT)")
    print(f"{'=' * 115}")
    print(jaccard_df.to_string())
    print(f"\n✅ Saved {out_csv}")

def main():
    for judge_name, paths in JUDGES.items():
        if os.path.exists(paths["orig_judge"]) and os.path.exists(paths["ts_judge"]):
            evaluate_for_judge(judge_name, paths)
        else:
            print(f"⚠️ Skipping {judge_name}: waiting for both {paths['orig_judge']} and {paths['ts_judge']}.")
        compute_jaccard_matrix_10x10()

if __name__ == "__main__":
    main()

