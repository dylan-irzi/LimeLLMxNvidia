#!/usr/bin/env bash
set -euo pipefail
dest="${1:-models}"
name=gemma-4-E2B-it-Q4_0.gguf
rev=2a8538c2e2d4687953a86c422c7c623cfd022880
digest=8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52
mkdir -p "$dest"
cd "$dest"
if [[ ! -e "$name" ]]; then
    curl --location --fail --retry 3 --continue-at - \
        "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/$rev/$name" \
        --output "$name.part"
    printf '%s  %s\n' "$digest" "$name.part" | sha256sum --check -
    mv -n "$name.part" "$name"
fi
printf '%s  %s\n' "$digest" "$name" | sha256sum --check -
