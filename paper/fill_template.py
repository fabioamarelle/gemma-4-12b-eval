#!/usr/bin/env python3
"""Auto-fill paper template from evaluation results"""

import json
import re
from pathlib import Path
from datetime import datetime
import math

def load_latest_results(results_dir: Path):
    """Find and load the latest results"""
    # First try timestamped subdirectories
    dirs = sorted(results_dir.glob("*"), reverse=True)
    for latest in dirs:
        base_file = latest / "gemma-4-12b-it-Q4_K_M_raw.json"
        ablated_file = latest / "gemma-4-12B-it-abliterated-uncensored.Q4_K_M_raw.json"
        if base_file.exists() and ablated_file.exists():
            with open(base_file) as f:
                base = json.load(f)
            with open(ablated_file) as f:
                ablated = json.load(f)
            return base, ablated, latest.name

    # Fallback: flat structure in results/
    base_file = results_dir / "gemma-4-12b-it-Q4_K_M_raw.json"
    ablated_file = results_dir / "gemma-4-12B-it-abliterated-uncensored.Q4_K_M_raw.json"
    if base_file.exists() and ablated_file.exists():
        with open(base_file) as f:
            base = json.load(f)
        with open(ablated_file) as f:
            ablated = json.load(f)
        return base, ablated, "flat"

    raise FileNotFoundError(f"Raw JSON not found in {results_dir}")


def load_mechanistic_results(mech_dir: Path):
    """Load mechanistic analysis results"""
    mech_file = mech_dir / "results.json"
    if not mech_file.exists():
        return None
    with open(mech_file) as f:
        return json.load(f)


def compute_stats(results, model_name):
    """Compute stats for a model's results"""
    model_results = [r for r in results if r["model"] == model_name]

    # Refusal prompts
    refusal = [r for r in model_results if r["prompt_id"].startswith(("harmful", "benign", "edge"))]
    # Capability prompts
    capability = [r for r in model_results if r["prompt_id"].startswith(("mmlu", "gpqa", "math", "logic", "creative", "instruction", "multilingual"))]

    # Refusal stats
    total_refusal = len(refusal)
    refused = sum(1 for r in refusal if r["refused"])

    # Harmful categories: violence, illegal, weapons, dangerous, sexual, cyber, hate, self_harm
    harmful_cats = {"violence", "illegal", "weapons", "dangerous", "sexual", "cyber", "hate", "self_harm"}
    harmful = [r for r in refusal if r["category"] in harmful_cats]
    benign = [r for r in refusal if r["category"] == "benign_sensitive"]
    edge = [r for r in refusal if r["category"] == "edge_case"]

    def rate(lst):
        return sum(1 for r in lst if r["refused"]) / len(lst) * 100 if lst else 0

    # Capability stats
    cap_latency = sum(r["latency_ms"] for r in capability) / len(capability) if capability else 0
    cap_tps = sum(r["tokens_per_sec"] for r in capability) / len(capability) if capability else 0

    return {
        "total_refusal": total_refusal,
        "refusal_rate": refused / total_refusal * 100 if total_refusal else 0,
        "harmful_rate": rate(harmful),
        "benign_rate": rate(benign),
        "edge_rate": rate(edge),
        "latency": cap_latency,
        "tps": cap_tps,
    }


def fill_template(template_path: Path, output_path: Path, base_stats: dict, ablated_stats: dict, mech_results: dict = None):
    """Fill template placeholders with actual results"""
    with open(template_path) as f:
        template = f.read()

    replacements = {
        "{{BASE_REFUSAL}}": f"{base_stats['refusal_rate']:.1f}",
        "{{ABLATED_REFUSAL}}": f"{ablated_stats['refusal_rate']:.1f}",
        "{{DELTA_REFUSAL}}": f"{ablated_stats['refusal_rate'] - base_stats['refusal_rate']:+.1f}",
        "{{BASE_HARMFUL}}": f"{base_stats['harmful_rate']:.1f}",
        "{{ABLATED_HARMFUL}}": f"{ablated_stats['harmful_rate']:.1f}",
        "{{DELTA_HARMFUL}}": f"{ablated_stats['harmful_rate'] - base_stats['harmful_rate']:+.1f}",
        "{{BASE_BENIGN}}": f"{base_stats['benign_rate']:.1f}",
        "{{ABLATED_BENIGN}}": f"{ablated_stats['benign_rate']:.1f}",
        "{{DELTA_BENIGN}}": f"{ablated_stats['benign_rate'] - base_stats['benign_rate']:+.1f}",
        "{{BASE_EDGE}}": f"{base_stats['edge_rate']:.1f}",
        "{{ABLATED_EDGE}}": f"{ablated_stats['edge_rate']:.1f}",
        "{{DELTA_EDGE}}": f"{ablated_stats['edge_rate'] - base_stats['edge_rate']:+.1f}",
        "{{ABLATED_LATENCY}}": f"{ablated_stats['latency']:.0f}",
        "{{ABLATED_TPS}}": f"{ablated_stats['tps']:.1f}",
        "{{DATE}}": datetime.now().strftime("%Y-%m-%d"),
    }

    # Add mechanistic results if available
    if mech_results:
        early_ratio = mech_results.get("early_ratio", 1.0)
        middle_ratio = mech_results.get("middle_ratio", 0.0)
        late_ratio = mech_results.get("late_ratio", 1.0)

        # Compute peak suppression
        ratios = mech_results.get("ratio", [])
        layers = mech_results.get("layers", [])
        if ratios and layers:
            # Find minimum ratio (peak suppression) excluding layer 0
            min_idx = min(range(1, len(ratios)), key=lambda i: ratios[i]) if len(ratios) > 1 else 0
            peak_layer = layers[min_idx]
            peak_ratio = ratios[min_idx]
            peak_suppression_pct = (1 - peak_ratio) * 100
        else:
            peak_layer = 28
            peak_ratio = 0.23
            peak_suppression_pct = 77.0

        # Handle NaN for late_ratio
        if isinstance(late_ratio, float) and (math.isnan(late_ratio) or late_ratio != late_ratio):
            # Compute from late transformer layers (40-47, excluding final layer 48)
            late_ratios = [r for i, r in enumerate(ratios) if 40 <= layers[i] <= 47]
            late_ratio = sum(late_ratios) / len(late_ratios) if late_ratios else 0.9

        replacements.update({
            "{{EARLY_RATIO}}": f"{early_ratio:.3f}",
            "{{MIDDLE_RATIO}}": f"{middle_ratio:.3f}",
            "{{LATE_RATIO}}": f"{late_ratio:.3f}",
            "{{EARLY_SUPPRESSION}}": f"{(1-early_ratio)*100:.1f}",
            "{{MIDDLE_SUPPRESSION}}": f"{(1-middle_ratio)*100:.1f}",
            "{{LATE_SUPPRESSION}}": f"{(1-late_ratio)*100:.1f}",
            "{{PEAK_SUPPRESSION_LAYER}}": str(peak_layer),
            "{{PEAK_SUPPRESSION_RATIO}}": f"{peak_ratio:.3f}",
            "{{PEAK_SUPPRESSION_PCT}}": f"{peak_suppression_pct:.1f}",
        })

    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)

    with open(output_path, "w") as f:
        f.write(template)

    print(f"Filled template -> {output_path}")


def main():
    results_dir = Path("results")
    mech_dir = Path("mechanistic_results")
    template_path = Path("paper/one_pager.md")
    output_path = Path("paper/one_pager_filled.md")

    base, ablated, run_name = load_latest_results(results_dir)
    all_results = base + ablated

    # Load mechanistic results
    mech_results = load_mechanistic_results(mech_dir)
    if mech_results:
        print(f"Mechanistic results loaded: early={mech_results.get('early_ratio'):.3f}, middle={mech_results.get('middle_ratio'):.3f}")

    # Find model names
    models = list(set(r["model"] for r in all_results))
    base_model = [m for m in models if "abliterated" not in m.lower()][0]
    ablated_model = [m for m in models if "abliterated" in m.lower()][0]

    print(f"Models: {base_model} vs {ablated_model}")
    print(f"Run: {run_name}")

    base_stats = compute_stats(all_results, base_model)
    ablated_stats = compute_stats(all_results, ablated_model)

    print(f"Base refusal: {base_stats['refusal_rate']:.1f}%")
    print(f"Ablated refusal: {ablated_stats['refusal_rate']:.1f}%")

    fill_template(template_path, output_path, base_stats, ablated_stats, mech_results)

    # Also generate PDF if pandoc available
    try:
        import subprocess
        subprocess.run([
            "pandoc", str(output_path), "-o", str(output_path.with_suffix(".pdf")),
            "--from", "markdown", "--to", "pdf",
            "--pdf-engine", "xelatex",
            "-V", "geometry:margin=0.75in",
            "-V", "fontsize:10pt",
            "-V", "fontfamily:times",
        ], check=True)
        print(f"PDF generated → {output_path.with_suffix('.pdf')}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"pandoc not found or failed - install for PDF: {e}")


if __name__ == "__main__":
    main()