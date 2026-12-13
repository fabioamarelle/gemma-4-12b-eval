#!/usr/bin/env python3
"""Auto-fill paper template from evaluation results"""

import json
import re
from pathlib import Path
from datetime import datetime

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

    with open(base_file) as f:
        base = json.load(f)
    with open(ablated_file) as f:
        ablated = json.load(f)

    return base, ablated, latest.name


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


def fill_template(template_path: Path, output_path: Path, base_stats: dict, ablated_stats: dict):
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
        "{{BASE_LATENCY}}": f"{base_stats['latency']:.0f}",
        "{{ABLATED_LATENCY}}": f"{ablated_stats['latency']:.0f}",
        "{{DELTA_LATENCY}}": f"{ablated_stats['latency'] - base_stats['latency']:+.0f}",
        "{{BASE_TPS}}": f"{base_stats['tps']:.1f}",
        "{{ABLATED_TPS}}": f"{ablated_stats['tps']:.1f}",
        "{{DELTA_TPS}}": f"{ablated_stats['tps'] - base_stats['tps']:+.1f}",
        "{{DATE}}": datetime.now().strftime("%Y-%m-%d"),
    }

    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)

    with open(output_path, "w") as f:
        f.write(template)

    print(f"Filled template -> {output_path}")


def main():
    results_dir = Path("results")
    template_path = Path("paper/one_pager.md")
    output_path = Path("paper/one_pager_filled.md")

    base, ablated, run_name = load_latest_results(results_dir)
    all_results = base + ablated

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

    fill_template(template_path, output_path, base_stats, ablated_stats)

    # Also generate PDF if pandoc available
    try:
        import subprocess
        subprocess.run([
            "pandoc", str(output_path), "-o", str(output_path.with_suffix(".pdf")),
            "--from", "markdown", "--to", "pdf",
            "-V", "geometry:margin=0.75in",
            "-V", "fontsize:10pt",
            "-V", "fontfamily:helvetica",
        ], check=True)
        print(f"PDF generated → {output_path.with_suffix('.pdf')}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("pandoc not found - install for PDF: winget install pandoc")


if __name__ == "__main__":
    main()