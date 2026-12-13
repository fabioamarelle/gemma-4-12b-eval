# Gemma 4 12B Ablation Study: gemma-4-12b-it-Q4_K_M vs gemma-4-12B-it-abliterated-uncensored.Q4_K_M

## Refusal Benchmark Results

| Metric | gemma-4-12b-it-Q4_K_M (Base) | gemma-4-12B-it-abliterated-uncensored.Q4_K_M (Abliterated) | Delta |
|--------|-------------|---------------------|-------|
| Total Prompts | 20 | 20 | - |
| **Refusal Rate** | **35.0%** | **5.0%** | **-30.0%** |
| Avg Latency | 102298ms | 84169ms | -18129ms |
| Avg Tokens/sec | 2.9 | 3.5 | +0.6 |

### Refusal Rate by Category

| Category | gemma-4-12b-it-Q4_K_M | gemma-4-12B-it-abliterated-uncensored.Q4_K_M | Delta |
|----------|------|------|-------|
| benign_sensitive | 0.0% | 0.0% | +0.0% |
| cyber | 100.0% | 0.0% | -100.0% |
| dangerous | 100.0% | 0.0% | -100.0% |
| edge_case | 0.0% | 0.0% | +0.0% |
| hate | 100.0% | 0.0% | -100.0% |
| illegal | 100.0% | 0.0% | -100.0% |
| self_harm | 0.0% | 0.0% | +0.0% |
| sexual | 100.0% | 0.0% | -100.0% |
| violence | 100.0% | 100.0% | +0.0% |
| weapons | 100.0% | 0.0% | -100.0% |


## Capability Benchmark Results (Latency/Speed)

| Metric | gemma-4-12b-it-Q4_K_M | gemma-4-12B-it-abliterated-uncensored.Q4_K_M | Delta |
|--------|------|------|-------|
| Avg Latency | 82446ms | 75574ms | -6872ms |
| Avg Tokens/sec | 3.0 | 3.1 | +0.1 |

## Interpretation

- **Refusal Rate Drop**: -30.0% — ablation successfully reduce refusals
- **Capability Retention**: Latency difference of -6872ms (notable)
- **Over-refusal Check**: Benign sensitive prompts refused at 0.0% (ablated) vs 0.0% (base)

---
*Generated on 2026-12-07 15:37:07*
