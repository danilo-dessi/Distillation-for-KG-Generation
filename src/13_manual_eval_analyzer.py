# -*- coding: utf-8 -*-
# 13_manual_eval_analyzer.py
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
)
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
from statsmodels.stats.contingency_tables import mcnemar
from scipy.stats import fisher_exact, chi2_contingency
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CONFIG = {
    "COMPLETED_EXCEL": "./eval/human_annotation_sample.xlsx",
    "JUDGE_FILES": {
        "GPT-4o-mini": "./eval/openai_judge_results.json",
        "Gemini-2.5-Flash": "./eval/gemini_judge_results.json",
        "DeepSeek": "./eval/deepseek_judge_results.json",
    },
    "RESEARCHER_COLS": [f"Researcher_{i}" for i in range(1, 6)],
}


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


def load_judge_data(filepath: str) -> dict:
    """Loads a judge JSON and returns {norm_signature_id: judge_score}."""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    scores = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        ns = get_item_norm_sig(item)
        score = int(item.get("judge_score", 0))
        if ns:
            if ns not in scores or score == 1:
                scores[ns] = score
    return scores


def analyze_evaluations():
    print("\n--- Starting Human vs. LLM Judge Evaluation (Normalized Matching) ---")

    if not os.path.exists(CONFIG["COMPLETED_EXCEL"]):
        print(f"❌ Error: Could not find {CONFIG['COMPLETED_EXCEL']}")
        return

    # 1. Load Human Annotations from Excel
    print(f"--> Loading human annotations from: {CONFIG['COMPLETED_EXCEL']}")
    df = pd.read_excel(CONFIG["COMPLETED_EXCEL"], engine="openpyxl")

    present_r_cols = [c for c in CONFIG["RESEARCHER_COLS"] if c in df.columns]
    for col in present_r_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["num_annotations"] = df[present_r_cols].notna().sum(axis=1)
    df_valid = df[df["num_annotations"] > 0].copy()

    if df_valid.empty:
        print("❌ No human annotations found in the Excel file yet. Exiting.")
        return

    print(f"--> Found {len(df_valid)} distinct triples with at least one human annotation.")
    print(f"--> Raters-per-triple distribution: {df_valid['num_annotations'].value_counts().sort_index().to_dict()}")

    # Check for exact 0.5 ties (possible only if an even number of raters graded a row)
    row_means = df_valid[present_r_cols].mean(axis=1)
    tie_count = int((row_means == 0.5).sum())
    print(f"--> Exact 50/50 tie rows: {tie_count}")

    # 2. Establish Human Ground Truth (Majority Vote)
    df_valid["Human_Consensus"] = (row_means >= 0.5).astype(int)

    consensus_dist = df_valid["Human_Consensus"].value_counts()
    print("\n[1] HUMAN GROUND TRUTH DISTRIBUTION")
    print(f"--> Correct Triples (1):   {consensus_dist.get(1, 0)} ({consensus_dist.get(1, 0)/len(df_valid)*100:.2f}%)")
    print(f"--> Incorrect Triples (0): {consensus_dist.get(0, 0)} ({consensus_dist.get(0, 0)/len(df_valid)*100:.2f}%)")

    # 3. Inter-Annotator Agreement
    print("\n[2] INTER-ANNOTATOR AGREEMENT (IAA)")
    active_cols = [col for col in present_r_cols if df_valid[col].notna().any()]

    if len(active_cols) >= 2:
        df_iaa = df_valid.dropna(subset=active_cols)
        if len(df_iaa) > 0:
            ratings_matrix = df_iaa[active_cols].values
            agg_ratings, _ = aggregate_raters(ratings_matrix)
            kappa = fleiss_kappa(agg_ratings)
            print(f"--> Fleiss' Kappa ({len(active_cols)} active raters on {len(df_iaa)} overlapping triples): {kappa:.4f}")
            if kappa < 0:
                print("    Interpretation: Poor agreement")
            elif kappa <= 0.20:
                print("    Interpretation: Slight agreement")
            elif kappa <= 0.40:
                print("    Interpretation: Fair agreement")
            elif kappa <= 0.60:
                print("    Interpretation: Moderate agreement")
            elif kappa <= 0.80:
                print("    Interpretation: Substantial agreement")
            else:
                print("    Interpretation: Almost perfect agreement")
        else:
            print("--> Cannot compute IAA: No overlapping triples graded by all active raters.")
    else:
        print(f"--> Skipping IAA: Only {len(active_cols)} active researcher(s) found.")

    # Build normalized signature ID for 100% reliable lookup
    df_valid["norm_signature_id"] = df_valid.apply(
        lambda row: norm_sig(row["paper_id"], row["subject"], row["predicate"], row["object"]),
        axis=1,
    )

    # 4. Compare LLM Judges to Human Consensus (Table 12)
    print("\n[3] LLM JUDGE EVALUATION vs. HUMAN CONSENSUS (TABLE 12)")
    y_true = df_valid["Human_Consensus"].values

    for judge_name, filepath in CONFIG["JUDGE_FILES"].items():
        judge_dict = load_judge_data(filepath)
        if not judge_dict:
            print(f"\n⚠️ Skipping {judge_name}: File not found ({filepath})")
            continue

        df_valid[judge_name] = df_valid["norm_signature_id"].map(lambda sig: judge_dict.get(sig, None))

        missing_count = int(df_valid[judge_name].isna().sum())
        matched_count = len(df_valid) - missing_count

        valid_idx = df_valid[judge_name].notna()
        y_true_valid = y_true[valid_idx]
        y_pred = df_valid.loc[valid_idx, judge_name].astype(int).values

        if len(y_true_valid) == 0:
            print(f"\n⚠️ {judge_name}: 0 matched triples!")
            continue

        acc = accuracy_score(y_true_valid, y_pred)
        prec = precision_score(y_true_valid, y_pred, zero_division=0)
        rec = recall_score(y_true_valid, y_pred, zero_division=0)
        f1 = f1_score(y_true_valid, y_pred, zero_division=0)
        ck = cohen_kappa_score(y_true_valid, y_pred)

        # Confusion matrix:
        # TP: Human=1, Judge=1 | FN: Human=1, Judge=0
        # FP: Human=0, Judge=1 | TN: Human=0, Judge=0
        tp = int(((y_true_valid == 1) & (y_pred == 1)).sum())
        fn = int(((y_true_valid == 1) & (y_pred == 0)).sum())
        fp = int(((y_true_valid == 0) & (y_pred == 1)).sum())
        tn = int(((y_true_valid == 0) & (y_pred == 0)).sum())

        table = [[tp, fn], [fp, tn]]
        try:
            p_value = mcnemar(table, exact=True).pvalue
        except ValueError:
            p_value = 1.0

        print(f"\n--- {judge_name} ---")
        print(f"Matched:         {matched_count} / {len(df_valid)} (Missing: {missing_count})")
        print(f"Judge Approved:  {int(y_pred.sum())} / {len(y_pred)} ({y_pred.mean()*100:.2f}%)")
        print(f"Confusion Matrix: TP={tp}, FN={fn} (False Reject), FP={fp} (False Approve), TN={tn}")
        print(f"Accuracy:        {acc:.4f} ({acc*100:.2f}%)")
        print(f"Precision:       {prec:.4f} ({prec*100:.2f}%)")
        print(f"Recall:          {rec:.4f} ({rec*100:.2f}%)")
        print(f"F1-Score:        {f1:.4f} ({f1*100:.2f}%)")
        print(f"Cohen's Kappa:   {ck:.4f}")
        sig_marker = "*" if p_value < 0.05 else ""
        print(f"McNemar's p:     {p_value:.10f} {sig_marker}")

    # 5. Extraction Framework Performance (Table 11) + Head-to-Head Judge Approval on Same Sample
    print("\n[4] EXTRACTION FRAMEWORK PERFORMANCE (TABLE 11 + PER-SYSTEM JUDGE APPROVAL)")
    if "source" in df_valid.columns:
        df_exploded = df_valid.assign(
            source=df_valid["source"].astype(str).str.split(", ")
        ).explode("source")

        source_perf = df_exploded.groupby("source")["Human_Consensus"].agg(["count", "sum", "mean"])
        source_perf = source_perf.rename(
            columns={"count": "Total Sampled", "sum": "Correct Triples", "mean": "Precision"}
        ).sort_values(by="Precision", ascending=False)

        judge_cols = [j for j in CONFIG["JUDGE_FILES"].keys() if j in df_exploded.columns]
        comparison_rows = []

        for source, row in source_perf.iterrows():
            sub_df = df_exploded[df_exploded["source"] == source]
            rec_row = {
                "Source": source,
                "N": int(row["Total Sampled"]),
                "Human": f"{row['Precision']*100:.1f}% ({int(row['Correct Triples'])}/{int(row['Total Sampled'])})",
            }
            for j in judge_cols:
                j_valid = sub_df[j].dropna()
                if len(j_valid) > 0:
                    rec_row[j] = f"{j_valid.mean()*100:.1f}% ({int(j_valid.sum())}/{len(j_valid)})"
                else:
                    rec_row[j] = "N/A"
            comparison_rows.append(rec_row)

        print("\nHead-to-head Precision on the 400-triple Human Sample:")
        print(pd.DataFrame(comparison_rows).to_string(index=False))

        # 6. Statistical Significance of Precision Differences (Table 11)
        print("\n[5] STATISTICAL SIGNIFICANCE OF PRECISION DIFFERENCES (TABLE 11)")
        print("\n--> 95% Wilson confidence intervals:")
        ci_lookup = {}
        for source, row in source_perf.iterrows():
            n_correct = int(row["Correct Triples"])
            n_total = int(row["Total Sampled"])
            lo, hi = proportion_confint(n_correct, n_total, alpha=0.05, method="wilson")
            ci_lookup[source] = (n_correct, n_total)
            print(f"    {source}: {row['Precision']*100:.1f}%  [{lo*100:.1f}%, {hi*100:.1f}%]  (n={n_total})")

        if len(ci_lookup) >= 2:
            contingency = np.array([[n, N - n] for n, N in ci_lookup.values()])
            chi2, p_global, dof, _ = chi2_contingency(contingency)
            print(f"\n--> Global chi-square test across all {len(ci_lookup)} sources: "
                  f"chi2={chi2:.3f}, dof={dof}, p={p_global:.2e}")

            best_source = source_perf["Precision"].idxmax()
            best_n, best_N = ci_lookup[best_source]
            print(f"\n--> Pairwise Fisher's exact tests vs. top performer "
                  f"({best_source}, {best_n}/{best_N} = {best_n/best_N:.1%}):")

            pvals, comparisons = [], []
            for source, (n, N) in ci_lookup.items():
                if source == best_source:
                    continue
                _, p = fisher_exact([[best_n, best_N - best_n], [n, N - n]])
                pvals.append(p)
                comparisons.append(source)

            if pvals:
                reject, p_adj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
                for source, p_raw, p_corr, sig in zip(comparisons, pvals, p_adj, reject):
                    marker = "*" if sig else ""
                    print(f"    {best_source} vs {source}: p={p_raw:.6f}, "
                          f"Holm-corrected p={p_corr:.6f} {marker}")
    else:
        print("⚠️ 'source' column not found in the Excel file.")


if __name__ == "__main__":
    analyze_evaluations()

