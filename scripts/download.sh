#!/bin/bash
# Download all public data and models needed for optional local-LM paths.
#
# Run on a node with internet access BEFORE submitting jobs. Compute nodes run
# with Hugging Face offline mode enabled, so model snapshots must exist locally.
#
# Estimated download/disk use: about 7-10 GB total for the two Hugging Face
# model snapshots below. The default offline reproduction does not require
# these snapshots, but optional local-LLM experiments do.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_ROOT="$PROJECT_ROOT/data/downloads/models"

mkdir -p "$MODEL_ROOT"

download_hf_model() {
    local repo_id="$1"
    local local_name="$2"
    local target_dir="$MODEL_ROOT/$local_name"
    local meta_file="$target_dir/.hf_model.json"
    local file_list="$target_dir/.hf_files.tsv"

    if [ -f "$target_dir/.complete" ]; then
        echo "Found $local_name at $target_dir"
        return 0
    fi

    mkdir -p "$target_dir"
    echo "Fetching file list for $repo_id"
    curl -fsSL "https://huggingface.co/api/models/$repo_id" -o "$meta_file"
    python3 - "$repo_id" "$meta_file" > "$file_list" <<'PY'
import json
import sys
from urllib.parse import quote

repo_id = sys.argv[1]
meta_file = sys.argv[2]
with open(meta_file, "r", encoding="utf-8") as handle:
    metadata = json.load(handle)

for sibling in metadata.get("siblings", []):
    filename = sibling.get("rfilename")
    if not filename:
        continue
    encoded = quote(filename, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded}"
    print(f"{url}\t{filename}")
PY

    echo "Downloading $repo_id to $target_dir"
    while IFS=$'\t' read -r url filename; do
        [ -n "$url" ] || continue
        mkdir -p "$target_dir/$(dirname "$filename")"
        if [ -f "$target_dir/$filename" ]; then
            echo "  found $filename"
            continue
        fi
        echo "  fetching $filename"
        curl -fL --retry 3 --continue-at - "$url" -o "$target_dir/$filename"
    done < "$file_list"
    touch "$target_dir/.complete"
}

download_hf_model "Qwen/Qwen2.5-1.5B-Instruct" "Qwen2.5-1.5B-Instruct"
download_hf_model "Qwen/Qwen3-1.7B" "Qwen3-1.7B"

echo "Download complete."
