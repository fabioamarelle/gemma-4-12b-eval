from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="unsloth/gemma-4-12b-it-GGUF",
    allow_patterns=["*Q4_K_M*"],
    local_dir="D:/gemma-4-12b-it-base-GGUF",
    local_dir_use_symlinks=False,
)

snapshot_download(
    repo_id="mradermacher/gemma-4-12B-it-abliterated-uncensored-GGUF",
    allow_patterns=["*Q4_K_M*"],
    local_dir="D:/gemma-4-12b-it-abliterated-GGUF",
    local_dir_use_symlinks=False,
)