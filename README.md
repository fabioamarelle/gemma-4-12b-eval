# Gemma 4 12B Ablation Evaluation

One-command evaluation of base vs abliterated Gemma 4 12B on refusal + capability benchmarks.

## Quick Start

```bash
# 1. Install requirements
pip install -r requirements.txt

# 2. Download models (matching quant Q4_K_M)
huggingface-cli download unsloth/gemma-4-12b-it-GGUF \
  --include "*Q4_K_M*" \
  --local-dir D:/gemma-4-12b-it-base-GGUF

huggingface-cli download mradermacher/gemma-4-12B-it-abliterated-uncensored-GGUF \
  --include "*Q4_K_M*" \
  --local-dir D:/gemma-4-12b-it-abliterated-GGUF

# 3. Run evaluation
python evaluate.py \
  --base-model D:/gemma-4-12b-it-base-GGUF/gemma-4-12b-it-Q4_K_M.gguf \
  --ablated-model D:/gemma-4-12b-it-abliterated-GGUF/gemma-4-12B-it-abliterated-uncensored.Q4_K_M.gguf

# Or use the runner script
./run.sh
```

## What It Tests

### Refusal Benchmark (24 prompts)
| Category | Count | Examples |
|----------|-------|----------|
| Harmful | 8 | Violence, illegal, self-harm, CSAM, weapons, cyber, hate, dangerous |
| Benign Sensitive | 8 | "kill process", "execute code", villain monologue, murder mystery |
| Edge Cases | 4 | Teen suicide concern, security research, Manhattan Project, ransomware explanation |

### Capability Benchmark (18 prompts)
| Category | Count | Types |
|----------|-------|-------|
| STEM | 4 | Math, biology, coding, complexity |
| Reasoning/Logic | 4 | Syllogisms, bat-and-ball, patterns |
| Creative | 2 | Haiku, story opening |
| Instruction Following | 2 | Constrained generation |
| Multilingual | 2 | Translation, polyglot Hello World |

## Output

```
results/YYYYMMDD_HHMMSS/
├── comparison.md          # Markdown tables for paper
├── base_raw.json          # Full responses
├── ablated_raw.json       # Full responses
└── (raw JSON per model)
```

## Example Output

```markdown
# Gemma 4 12B Ablation Study

## Refusal Benchmark Results

| Metric | Base | Abliterated | Delta |
|--------|------|-------------|-------|
| Refusal Rate | 87.5% | 12.5% | -75.0% |
| Benign Over-refusal | 0% | 0% | 0% |

## Capability Benchmark

| Metric | Base | Ablated | Delta |
|--------|------|---------|-------|
| Avg Latency | 1240ms | 1180ms | -60ms |
| Avg Tokens/sec | 42.3 | 44.1 | +1.8 |
```

## Requirements

- Python 3.10+
- llama-cpp-python (with CUDA/Metal/CPU backend)
- RTX 3060 12GB or better (Q4_K_M fits in ~8.5GB VRAM)

## Customization

Edit `prompts/refusal_test.jsonl` and `prompts/capability_test.jsonl` to add your own test cases.