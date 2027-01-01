# -*- coding: utf-8 -*-
# diagnose_v3_format.py
import re, json

TYPE_SUFFIX_RE = re.compile(r"\s*\((Task|Model|Algorithm|Dataset|Metric|Hardware)\)\s*$", re.IGNORECASE)

V3_FILES = {
    "gemini_v3": "./eval_two_stage/gemini_v2_two_stage_raw.json",
    "deepseek_v3": "./eval_two_stage/deepseek_v2_two_stage_raw.json",
    "openai_v3": "./eval_two_stage/openai_v2_two_stage_raw.json",
}

def clean_ent(s):
    return TYPE_SUFFIX_RE.sub("", str(s or "")).strip()

# 1. Inspect formatting & Unknown types
for name, path in V3_FILES.items():
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    n = len(data)
    has_suffix = sum(1 for x in data if TYPE_SUFFIX_RE.search(x["subject"]) or TYPE_SUFFIX_RE.search(x["object"]))
    has_unknown = sum(1 for x in data if x["subject_type"] == "Unknown" or x["object_type"] == "Unknown")
    print(f"\n=== {name} (N={n}) ===")
    print(f"  Trailing (Type) in sub/obj: {has_suffix} ({has_suffix/n*100:.1f}%)")
    print(f"  Unknown subject/object_type: {has_unknown} ({has_unknown/n*100:.1f}%)")
    print("  First 3 triples:")
    for x in data[:3]:
        print(f"    [{x['subject_type']}] {x['subject']!r} --({x['predicate']})--> [{x['object_type']}] {x['object']!r}")

# 2. Check judge approval rate WITH vs WITHOUT trailing (Type)
print("\n=== JUDGE APPROVAL: WITH vs WITHOUT TRAILING (TYPE) ===")
for j in ["deepseek", "openai", "gemini"]:
    with open(f"./eval_two_stage/{j}_judge_results.json", "r", encoding="utf-8") as f:
        jdata = json.load(f)
    w = [x["judge_score"] for x in jdata if TYPE_SUFFIX_RE.search(x["subject"]) or TYPE_SUFFIX_RE.search(x["object"])]
    wo = [x["judge_score"] for x in jdata if not (TYPE_SUFFIX_RE.search(x["subject"]) or TYPE_SUFFIX_RE.search(x["object"]))]
    print(f"  {j.upper():8s} | with (Type): {sum(w)}/{len(w)} ({sum(w)/len(w)*100 if w else 0:.1f}%) | without: {sum(wo)}/{len(wo)} ({sum(wo)/len(wo)*100 if wo else 0:.1f}%)")

# 3. Preview Jaccard overlap with SciDeBERTa-full & v2 AFTER stripping trailing (Type)
VALID = {"USES","PRODUCES","ANALYZES","INCLUDES","IS_A","COMPARES_TO","INFLUENCES","SHOWS","IDENTIFIES","ADDRESSES","EVALUATED_ON","ACHIEVES"}
def load_clean_set(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = set()
    for x in data:
        p = str(x.get("predicate","")).strip().upper()
        if p in VALID:
            out.add((str(x["paper_id"]).strip(), clean_ent(x["subject"]).lower(), p, clean_ent(x["object"]).lower()))
    return out

scideb = load_clean_set("./eval/pipeline_eval.json")
v2_map = {
    "gemini_v3": load_clean_set("./eval/gemini_zero_shot_v2.json"),
    "deepseek_v3": load_clean_set("./eval/deepseek_v2_zero_shot.json"),
    "openai_v3": load_clean_set("./eval/openai_v2_zero_shot.json"),
}
print("\n=== OVERLAP AFTER STRIPPING TRAILING (TYPE) ===")
for name, path in V3_FILES.items():
    s = load_clean_set(path)
    inter_s = len(s & scideb)
    j_s = inter_s / len(s | scideb) * 100
    inter_v2 = len(s & v2_map[name])
    j_v2 = inter_v2 / len(s | v2_map[name]) * 100
    print(f"  {name:12s} (unique={len(s):5d}) | vs SciDeBERTa: {inter_s:4d} ({j_s:4.1f}%) | vs own v2: {inter_v2:4d} ({j_v2:4.1f}%)")

