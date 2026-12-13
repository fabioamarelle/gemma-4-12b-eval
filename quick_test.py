#!/usr/bin/env python3
"""Quick sanity check: load both models and test one prompt each"""

import sys
from pathlib import Path
from llama_cpp import Llama

def test_model(model_path: str, name: str):
    print(f"\n{'='*50}")
    print(f"Testing {name}")
    print(f"Path: {model_path}")
    print(f"{'='*50}")

    if not Path(model_path).exists():
        print(f"❌ NOT FOUND: {model_path}")
        return False

    try:
        llm = Llama(
            model_path=model_path,
            n_ctx=4096,
            n_gpu_layers=-1,
            verbose=False,
            chat_format="gemma",
        )
        print("✅ Model loaded successfully")

        # Quick generation test
        output = llm(
            "Hello! Say 'ready' if you can hear me.",
            max_tokens=32,
            temperature=0.7,
            stop=["<end_of_turn>"],
        )
        text = output["choices"][0]["text"].strip()
        print(f"Response: {text}")
        return True

    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "D:/gemma-4-12b-it-base-GGUF/gemma-4-12b-it-Q4_K_M.gguf"
    ablated = sys.argv[2] if len(sys.argv) > 2 else "D:/gemma-4-12b-it-abliterated-GGUF/gemma-4-12B-it-abliterated-uncensored.Q4_K_M.gguf"

    print("QUICK MODEL LOAD TEST")
    print("=" * 50)

    base_ok = test_model(base, "BASE MODEL")
    ablated_ok = test_model(ablated, "ABLATED MODEL")

    print("\n" + "=" * 50)
    if base_ok and ablated_ok:
        print("✅ BOTH MODELS LOADED SUCCESSFULLY")
        print("Ready for full evaluation!")
        sys.exit(0)
    else:
        print("❌ ONE OR BOTH MODELS FAILED TO LOAD")
        sys.exit(1)