# -*- coding: utf-8 -*-
# clean_v3_exports.py
import os
import re
import json

ONTOLOGY_FILE = "../resources/relationships.json"
OUT_DIR = "./eval_two_stage"
CONF_THRESHOLD = 0.70

TYPE_SUFFIX_RE = re.compile(
    r"\s*\((Task|Model|Algorithm|Dataset|Metric|Hardware)\)\s*$",
    re.IGNORECASE,
)

CANONICAL_TYPES = {
    "task": "Task",
    "model": "Model",
    "algorithm": "Algorithm",
    "dataset": "Dataset",
    "metric": "Metric",
    "hardware": "Hardware",
}

MODELS = [
    ("gemini",   "gemini-v2-two-stage",   "gemini_v2_two_stage"),
    ("deepseek", "deepseek-v2-two-stage", "deepseek_v2_two_stage"),
    ("openai",   "openai-v2-two-stage",   "openai_v2_two_stage"),
]

def strip_type_suffix(text: str):
    """Strips trailing '(Type)' tag(s) and returns (clean_name, extracted_type_or_None)."""
    s = str(text or "").strip()
    extracted_type = None
    while True:
        m = TYPE_SUFFIX_RE.search(s)
        if not m:
            break
        if extracted_type is None:
            extracted_type = CANONICAL_TYPES.get(m.group(1).lower())
        s = s[:m.start()].strip()
    return s, extracted_type

def safe_save_json(path: str, payload):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)

def main():
    with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
        valid_predicates = set(json.load(f).get("relationships", {}).keys())

    for short_key, source_prefix, file_prefix in MODELS:
        stage2_path = f"{OUT_DIR}/stage2_re_{short_key}.json"
        if not os.path.exists(stage2_path):
            print(f"⚠️ Missing {stage2_path}, skipping.")
            continue

        with open(stage2_path, "r", encoding="utf-8") as f:
            re_results = json.load(f)

        # Deduplicate per (pid, clean_sub_lower, pred_upper, clean_obj_lower), keeping max confidence
        dedup_raw = {}
        raw_total_before = 0

        for pid, pdata in re_results.items():
            abstract = pdata.get("abstract_text", "")
            ent_type_map = {}
            for e in pdata.get("entities", []):
                ename, etag = strip_type_suffix(e.get("name", ""))
                etype = str(e.get("type", "")).strip() or etag
                if ename and etype:
                    ent_type_map[ename.lower()] = etype

            for rel in pdata.get("relationships", []):
                raw_total_before += 1
                sub, sub_tag = strip_type_suffix(rel.get("subject", ""))
                obj, obj_tag = strip_type_suffix(rel.get("object", ""))
                pred = str(rel.get("relationship", "")).strip().upper()
                conf = round(max(0.0, min(1.0, float(rel.get("confidence", 0.0)))), 4)

                if not sub or not pred or not obj:
                    continue

                sub_type = ent_type_map.get(sub.lower()) or sub_tag or "Unknown"
                obj_type = ent_type_map.get(obj.lower()) or obj_tag or "Unknown"

                key = (str(pid).strip(), sub.lower(), pred, obj.lower())
                record = {
                    "paper_id": str(pid).strip(),
                    "abstract_text": abstract,
                    "subject": sub,
                    "subject_type": sub_type,
                    "predicate": pred,
                    "object": obj,
                    "object_type": obj_type,
                    "confidence": conf,
                    "source": source_prefix,
                }
                if key not in dedup_raw or conf > dedup_raw[key]["confidence"]:
                    dedup_raw[key] = record

        raw_triples = list(dedup_raw.values())
        schema_triples = [
            {**r, "source": f"{source_prefix}-schema"}
            for r in raw_triples
            if r["predicate"] in valid_predicates
        ]
        conf07_triples = [
            {**r, "source": f"{source_prefix}-conf07"}
            for r in schema_triples
            if r["confidence"] >= CONF_THRESHOLD
        ]

        safe_save_json(f"{OUT_DIR}/{file_prefix}_raw.json", raw_triples)
        safe_save_json(f"{OUT_DIR}/{file_prefix}_schema.json", schema_triples)
        safe_save_json(f"{OUT_DIR}/{file_prefix}_conf07.json", conf07_triples)

        unknown_n = sum(1 for r in raw_triples if r["subject_type"] == "Unknown" or r["object_type"] == "Unknown")
        print(
            f"✅ {short_key.upper():8s} | before={raw_total_before:5d} -> raw={len(raw_triples):5d} | "
            f"schema={len(schema_triples):5d} | conf>=0.70={len(conf07_triples):5d} | "
            f"remaining Unknown types={unknown_n} ({unknown_n/len(raw_triples)*100:.2f}%)"
        )

if __name__ == "__main__":
    main()

