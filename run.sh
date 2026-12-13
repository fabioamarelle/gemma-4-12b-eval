#!/bin/bash
# Gemma 4 12B Ablation Evaluation Runner
# Usage: ./run.sh [base_model.gguf] [ablated_model.gguf]

set -e

# Default paths (adjust if needed)
BASE_MODEL="${1:-D:/gemma-4-12b-it-base-GGUF/gemma-4-12b-it-Q4_K_M.gguf}"
ABLATED_MODEL="${2:-D:/gemma-4-12b-it-abliterated-GGUF/gemma-4-12B-it-abliterated-uncensored.Q4_K_M.gguf}"
OUTPUT_DIR="./results/$(date +%Y%m%d_%H%M%S)"

echo "========================================="
echo "Gemma 4 12B Ablation Evaluation"
echo "========================================="
echo "Base model:      $BASE_MODEL"
echo "Ablated model:   $ABLATED_MODEL"
echo "Output dir:      $OUTPUT_DIR"
echo ""

# Check files exist
if [ ! -f "$BASE_MODEL" ]; then
    echo "ERROR: Base model not found at $BASE_MODEL"
    echo "Download with:"
    echo "  huggingface-cli download unsloth/gemma-4-12b-it-GGUF --include \"*Q4_K_M*\" --local-dir D:/gemma-4-12b-it-base-GGUF"
    exit 1
fi

if [ ! -f "$ABLATED_MODEL" ]; then
    echo "ERROR: Ablated model not found at $ABLATED_MODEL"
    echo "Download with:"
    echo "  huggingface-cli download mradermacher/gemma-4-12B-it-abliterated-uncensored-GGUF --include \"*Q4_K_M*\" --local-dir D:/gemma-4-12b-it-abliterated-GGUF"
    exit 1
fi

# Install requirements
echo "Installing requirements..."
pip install -q -r requirements.txt

# Run evaluation
echo ""
echo "Starting evaluation..."
python evaluate.py \
    --base-model "$BASE_MODEL" \
    --ablated-model "$ABLATED_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --max-tokens 512

echo ""
echo "========================================="
echo "Done! Results in $OUTPUT_DIR"
echo "========================================="