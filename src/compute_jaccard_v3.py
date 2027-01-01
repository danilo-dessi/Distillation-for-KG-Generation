# -*- coding: utf-8 -*-
# compute_jaccard_v3.py
import json
import pandas as pd

VALID_PREDICATES = {
    "USES", "PRODUCES", "ANALYZES", "INCLUDES", "IS_A", "COMPARES_TO",
    "INFLUENCES", "SHOWS", "IDENTIFIES", "ADDRESSES", "EVALUATED_ON", "ACHIEVES"
}

MODELS = [
    ("SciDeBERTa-full",        "SciDeB", "./eval/pipeline_eval.json"),
    ("Gemini-2.5 Flash (v1)",  "Gem-v1", "./eval/gemini_zero_shot.json"),
    ("Gemini-2.5 Flash (v2)",  "Gem-v2", "./eval/gemini_zero_shot_v2.json"),
    ("Gemini-2.5 Flash (v3)",  "Gem-v3", "./eval_two_stage/gemini_v2_two_stage_raw.json"),
    ("DeepSeek-V3 (v1)",       "DS-v1",  "./eval/deepseek_zero_shot.json"),
    ("DeepSeek-V3 (v2)",       "DS-v2",  "./eval/deepseek_v2_zero_shot.json"),
    ("DeepSeek-V3 (v3)",       "DS-v3",  "./eval_two_stage/deepseek_v2_two_stage_raw.json"),
    ("GPT-4o mini (v1)",       "GPT-v1", "./eval/openai_zero_shot.json"),
    ("GPT-4o mini (v2)",       "GPT-v2", "./eval/openai_v2_zero_shot.json"),
    ("GPT-4o mini (v3)",       "GPT-v3", "./eval_two_stage/openai_v2_two_stage_raw.json"),
]

sets = {}
for full_name, short_name, path in MODELS:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    s = set()
    for item in data:
        pred = str(item.get("predicate", "")).strip().upper()
        if pred not in VALID_PREDICATES:
            continue
        pid = str(item.get("paper_id", "")).strip()
        sub = str(item.get("subject", "")).strip().lower()
        obj = str(item.get("object", "")).strip().lower()
        s.add((f"{pid}|{sub}|{pred}|{obj}", pred))
    sets[full_name] = s

names = [m[0] for m in MODELS]
short_names = [m[1] for m in MODELS]

df = pd.DataFrame(index=names, columns=short_names, dtype=object)
latex_rows = []

for i, n1 in enumerate(names):
    row_cells = [f"\\textbf{{{n1}}}"]
    for j, n2 in enumerate(names):
        if j > i:
            df.iloc[i, j] = "-"
            row_cells.append("-")
        else:
            inter = len(sets[n1].intersection(sets[n2]))
            union = len(sets[n1].union(sets[n2]))
            jacc = (inter / union * 100) if union else 0.0
            cell = f"{inter:,} ({jacc:.1f}%)"
            df.iloc[i, j] = cell
            row_cells.append(cell.replace("%", "\\%"))
    latex_rows.append(" & ".join(row_cells) + " \\\\")

print(df.to_string())
print("\n--- LATEX ROWS ---")
print("\n".join(latex_rows))

