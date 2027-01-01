# -*- coding: utf-8 -*-
# compute_v1_costs.py
import os
import json
import glob
import tiktoken

OUT_DIR = "./eval_two_stage"
ONTOLOGY_FILE = "../resources/relationships.json"

# Frozen June 26, 2026 pricing ($ per 1M tokens) matching Table 14
PRICING = {
    "gemini":   ("Gemini-2.5 Flash (v1)", 0.30, 2.50),
    "openai":   ("GPT-4o mini (v1)",      0.15, 0.60),
    "deepseek": ("DeepSeek-V3 (v1)",      0.27, 1.10),
}

# Match these to your exact Stage 1 / Stage 2 system+instruction templates
# (excluding the abstract text, entity list, and relationships.json payload, which are added automatically)
NER_INSTRUCTION_OVERHEAD_TOKENS = 180   # <-- replace if you want exact template count from your NER script
RE_INSTRUCTION_OVERHEAD_TOKENS  = 160   # <-- replace if you want exact template count from your RE script

enc = tiktoken.get_encoding("cl100k_base")

def ntok(text: str) -> int:
    return len(enc.encode(str(text or "")))

def main():
    print("Files in ./eval_two_stage:", sorted(glob.glob(f"{OUT_DIR}/*.json")))

    with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
        onto_str = json.dumps(json.load(f), ensure_ascii=False)
    onto_tokens = ntok(onto_str)
    print(f"Ontology JSON tokens: {onto_tokens}\n")

    print(f"{'Model':<24} | {'S1 In':>6} {'S1 Out':>6} | {'S2 In':>6} {'S2 Out':>6} | {'Tot In':>6} {'Tot Out':>7} | {'Cost(1k)':>8} | {'Cost(1M)':>10}")
    print("-" * 108)

    latex_rows = []
    for key, (label, p_in, p_out) in PRICING.items():
        s1_path = f"{OUT_DIR}/stage1_ner_{key}.json"
        s2_path = f"{OUT_DIR}/stage2_re_{key}.json"

        s1_data = json.load(open(s1_path, "r", encoding="utf-8")) if os.path.exists(s1_path) else {}
        s2_data = json.load(open(s2_path, "r", encoding="utf-8")) if os.path.exists(s2_path) else {}

        all_pids = sorted(set(s1_data.keys()) | set(s2_data.keys()))
        n_papers = len(all_pids)
        if n_papers == 0:
            print(f"⚠️ No data found for {key}")
            continue

        # Check if raw API usage fields were saved
        sample = next(iter(s2_data.values()))
        if any(k in sample for k in ("usage", "input_tokens", "prompt_tokens")):
            print(f"ℹ️ Usage metadata detected in {s2_path}: keys={list(sample.keys())}")

        tot_s1_in = tot_s1_out = tot_s2_in = tot_s2_out = 0
        for pid in all_pids:
            rec1 = s1_data.get(pid, s2_data.get(pid, {}))
            rec2 = s2_data.get(pid, {})

            abstract = rec1.get("abstract_text") or rec2.get("abstract_text", "")
            entities = rec1.get("entities", rec2.get("entities", []))
            rels     = rec2.get("relationships", [])

            abs_tok = ntok(abstract)
            ent_json_tok = ntok(json.dumps(entities, ensure_ascii=False))
            ent_prompt_list = [f"{e.get('name', '')} ({e.get('type', '')})" for e in entities]
            ent_list_tok = ntok(json.dumps(ent_prompt_list, ensure_ascii=False))
            rel_json_tok = ntok(json.dumps(rels, ensure_ascii=False))

            # Stage 1 runs on every abstract
            tot_s1_in  += NER_INSTRUCTION_OVERHEAD_TOKENS + abs_tok
            tot_s1_out += ent_json_tok

            # Stage 2 runs whenever >=2 entities were found (or paper present in stage2)
            if pid in s2_data and len(entities) >= 2:
                tot_s2_in  += RE_INSTRUCTION_OVERHEAD_TOKENS + onto_tokens + abs_tok + ent_list_tok
                tot_s2_out += rel_json_tok

        avg_s1_in  = tot_s1_in / n_papers
        avg_s1_out = tot_s1_out / n_papers
        avg_s2_in  = tot_s2_in / n_papers
        avg_s2_out = tot_s2_out / n_papers

        avg_in  = round(avg_s1_in + avg_s2_in)
        avg_out = round(avg_s1_out + avg_s2_out)

        cost_1m = avg_in * p_in + avg_out * p_out
        cost_1k = cost_1m / 1000.0

        print(
            f"{label:<24} | {avg_s1_in:6.1f} {avg_s1_out:6.1f} | {avg_s2_in:6.1f} {avg_s2_out:6.1f} | "
            f"{avg_in:6d} {avg_out:7d} | ${cost_1k:7.2f} | ${cost_1m:9,.2f}"
        )
        latex_rows.append(
            f"\\red{{{label}}} & \\red{{{avg_in:,}}} & \\red{{{avg_out:,}}} & "
            f"\\${p_in:.2f} & \\${p_out:.2f} & \\red{{\\${cost_1k:.2f}}} & \\red{{\\${cost_1m:,.2f}}} \\\\"
        )

    print("\n--- LATEX ROWS FOR TABLE 14 ---")
    print("\n".join(latex_rows))

if __name__ == "__main__":
    main()

