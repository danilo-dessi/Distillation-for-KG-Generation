# -*- coding: utf-8 -*-
# 14_scalability_metrics_v1.py
import os
import json
import tiktoken
import numpy as np

OUT_DIR = "./eval_two_stage"
ONTOLOGY_FILE = "../resources/relationships.json"

# Frozen June 26, 2026 API pricing ($ per 1M tokens), matching Table 14
MODELS = [
    ("gemini",   "Gemini-2.5 Flash (v1)", 0.30, 2.50),
    ("openai",   "GPT-4o mini (v1)",      0.15, 0.60),
    ("deepseek", "DeepSeek-V3 (v1)",      0.27, 1.10),
]

def load_ontology_prompt():
    """Exact same ontology loader as 14_scalability_metrics.py."""
    with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
        ontology_data = json.load(f)
    relationships = ontology_data.get("relationships", {})
    lines = ["\nALLOWED PREDICATES AND THEIR DEFINITIONS:"]
    for predicate, details in relationships.items():
        definition = details.get("definition", "")
        lines.append(f"- {predicate}: {definition}")
    return "\n".join(lines)

# Replace these two static templates with your exact Stage 1 / Stage 2 prompt
# headers from your two-stage runner script if they differ noticeably in length.
STAGE1_NER_HEADER = """You are an expert AI researcher performing Named Entity Recognition (NER).
Extract exact scientific entity spans from the abstract and classify each into one of six types: Task, Model, Algorithm, Dataset, Metric, Hardware.
Return a strict JSON object with an "entities" list of {"name": "...", "type": "..."} items.

Abstract:
"""

def get_stage2_re_header(ontology_text: str) -> str:
    return f"""You are an expert AI researcher performing Relation Extraction (RE).
Given the abstract and the list of extracted entities below, identify explicit directed relationships among those entities.
CRITICAL INSTRUCTION: subject and object MUST EXACTLY match one of the provided entities, and relationship MUST be one of the allowed predicates below. Return a strict JSON object with a "relationships" list of {{"subject": "...", "relationship": "...", "object": "...", "confidence": 0.0-1.0}} items.
{ontology_text}

Abstract:
"""

def main():
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    ontology_text = load_ontology_prompt()

    s1_header_tok = len(encoding.encode(STAGE1_NER_HEADER))
    s2_header_tok = len(encoding.encode(get_stage2_re_header(ontology_text)))
    print(f"Tokenizer: {encoding.name} | Stage 1 header: {s1_header_tok} tok | Stage 2 header (incl. ontology): {s2_header_tok} tok\n")

    print(
        f"{'Model':<23} | {'N':>4} | {'S1 In':>5} {'S1 Out':>6} | "
        f"{'S2 In':>5} {'S2 Out':>6} | {'Tot In':>6} {'Tot Out':>7} | "
        f"{'Cost(1k)':>8} | {'Est. Cost(1M)':>13}"
    )
    print("-" * 108)

    latex_rows = []
    for key, label, p_in, p_out in MODELS:
        s1_path = f"{OUT_DIR}/stage1_ner_{key}.json"
        s2_path = f"{OUT_DIR}/stage2_re_{key}.json"

        with open(s1_path, "r", encoding="utf-8") as f:
            s1_data = json.load(f)
        with open(s2_path, "r", encoding="utf-8") as f:
            s2_data = json.load(f)

        all_pids = sorted(set(s1_data.keys()) | set(s2_data.keys()))

        s1_in_list, s1_out_list = [], []
        s2_in_list, s2_out_list = [], []

        for pid in all_pids:
            rec1 = s1_data.get(pid, s2_data.get(pid, {}))
            rec2 = s2_data.get(pid, {})

            abstract = rec1.get("abstract_text") or rec2.get("abstract_text", "")
            entities = rec1.get("entities", rec2.get("entities", []))
            rels = rec2.get("relationships", [])

            abs_tok = len(encoding.encode(str(abstract)))

            # Stage 1 (NER) always runs
            s1_in = s1_header_tok + abs_tok
            s1_out = len(encoding.encode(json.dumps({"entities": entities}, ensure_ascii=False)))

            # Stage 2 (RE) runs when >= 2 entities were extracted (or present in stage2)
            if pid in s2_data and len(entities) >= 2:
                ent_list = [f"{e.get('name', '')} ({e.get('type', '')})" for e in entities]
                ent_block = "\nEntities:\n" + json.dumps(ent_list, ensure_ascii=False)
                s2_in = s2_header_tok + abs_tok + len(encoding.encode(ent_block))
                s2_out = len(encoding.encode(json.dumps({"relationships": rels}, ensure_ascii=False)))
            else:
                s2_in, s2_out = 0, 0

            s1_in_list.append(s1_in)
            s1_out_list.append(s1_out)
            s2_in_list.append(s2_in)
            s2_out_list.append(s2_out)

        avg_s1_in, avg_s1_out = np.mean(s1_in_list), np.mean(s1_out_list)
        avg_s2_in, avg_s2_out = np.mean(s2_in_list), np.mean(s2_out_list)

        tot_in = int(round(avg_s1_in + avg_s2_in))
        tot_out = int(round(avg_s1_out + avg_s2_out))

        cost_1m = tot_in * p_in + tot_out * p_out
        cost_1k = cost_1m / 1000.0

        print(
            f"{label:<23} | {len(all_pids):>4d} | {avg_s1_in:5.0f} {avg_s1_out:6.0f} | "
            f"{avg_s2_in:5.0f} {avg_s2_out:6.0f} | {tot_in:6d} {tot_out:7d} | "
            f"${cost_1k:7.2f} | ${cost_1m:12,.2f}"
        )
        latex_rows.append(
            f"\\red{{{label}}} & \\red{{{tot_in:,}}} & \\red{{{tot_out:,}}} & "
            f"\\${p_in:.2f} & \\${p_out:.2f} & \\red{{\\${cost_1k:.2f}}} & \\red{{\\${cost_1m:,.2f}}} \\\\"
        )

    print("\n--- LATEX ROWS FOR TABLE 14 ---")
    print("\n".join(latex_rows))

if __name__ == "__main__":
    main()

