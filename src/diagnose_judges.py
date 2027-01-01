# -*- coding: utf-8 -*-
# diagnose_judges.py (Read-only diagnostic)
import os, glob, json
from collections import defaultdict

def norm_sig(pid, sub, pred, obj):
    return f"{str(pid).strip()}|{str(sub).strip().lower()}|{str(pred).strip().upper()}|{str(obj).strip().lower()}"

def norm_sig_str(sig):
    p = str(sig).split("|")
    return f"{p[0].strip()}|{p[1].strip().lower()}|{p[2].strip().upper()}|{p[3].strip().lower()}" if len(p) == 4 else sig.lower()

print("=== 1. ORIGINAL ./eval/*_judge_results.json HEALTH ===")
for j in ["deepseek", "openai", "gemini"]:
    path = f"./eval/{j}_judge_results.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total = len(data)
    approved = sum(1 for x in data if x.get("judge_score") == 1)
    by_paper = defaultdict(list)
    has_upper = 0
    for x in data:
        by_paper[x.get("paper_id")].append(x.get("judge_score", 0))
        sub = str(x.get("subject", ""))
        obj = str(x.get("object", ""))
        if sub != sub.lower() or obj != obj.lower():
            has_upper += 1
    all_zero_papers = sum(1 for scores in by_paper.values() if len(scores) >= 2 and all(s == 0 for s in scores))
    print(f"{j.upper():8s} | total={total:5d} | approved={approved:5d} ({approved/total*100:5.1f}%) | "
          f"cased_ent={has_upper/total*100:5.1f}% | all-0 papers={all_zero_papers}/{len(by_paper)}")

print("\n=== 2. CASE-SENSITIVITY CHECK PER FILE IN ./eval/ (DEEPSEEK & GEMINI JUDGES) ===")
eval_files = sorted([f for f in glob.glob("./eval/*.json") if "judge" not in os.path.basename(f).lower()])
for j in ["deepseek", "openai", "gemini"]:
    with open(f"./eval/{j}_judge_results.json", "r", encoding="utf-8") as f:
        jdata = json.load(f)
    raw_map = {x["signature_id"]: x.get("judge_score", 0) for x in jdata if "signature_id" in x}
    norm_map = {}
    for x in jdata:
        if "signature_id" in x:
            ns = norm_sig_str(x["signature_id"])
            if ns not in norm_map or x.get("judge_score", 0) == 1:
                norm_map[ns] = x.get("judge_score", 0)

    print(f"\n--- {j.upper()} JUDGE ---")
    print(f"{'Source File':32s} | {'N':6s} | {'Cased%':6s} | {'Old 12_eval Lookup':18s} | {'Case-Insensitive':16s}")
    for fp in eval_files:
        src = os.path.basename(fp).replace(".json", "")
        with open(fp, "r", encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list):
            continue
        n = len(items)
        cased = sum(1 for x in items if str(x.get("subject","")) != str(x.get("subject","")).lower() or str(x.get("object","")) != str(x.get("object","")).lower())
        old_hits = sum(1 for x in items if raw_map.get(norm_sig(x.get("paper_id"), x.get("subject",""), x.get("predicate",""), x.get("object","")), 0) == 1)
        new_hits = sum(1 for x in items if norm_map.get(norm_sig(x.get("paper_id"), x.get("subject",""), x.get("predicate",""), x.get("object","")), 0) == 1)
        print(f"{src:32s} | {n:6d} | {cased/n*100:5.1f}% | {old_hits:5d} ({old_hits/n*100:5.1f}%)     | {new_hits:5d} ({new_hits/n*100:5.1f}%)")

