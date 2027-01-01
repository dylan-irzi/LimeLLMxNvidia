#!/usr/bin/env bash
# Prueba completa en el equipo con la GPU. Lo guarda todo en un archivo de resultados.
#   bash server.sh modelo.gguf [llama-bench]
# No instala ni cambia nada. Con la ruta de un llama-bench compilado con CUDA mide también llama.cpp.
set -uo pipefail
model=${1:?uso: server.sh modelo.gguf [llama-bench]}; rival=${2:-}
here=$(cd "$(dirname "$0")" && pwd)
exe=${LIMELLM:-}
for f in "$here/limellm" "$here/../target/release/limellm"; do [[ -z $exe && -x $f ]] && exe=$f; done
[[ -n $exe ]] || { echo "No encuentro limellm: compila con 'cargo build --release' o define LIMELLM" >&2; exit 1; }
out=resultados-$(date +%Y%m%d-%H%M%S).txt
{
    echo "== equipo"; uname -sr; ldd --version 2>/dev/null | head -1
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv
    echo "== kernels"; "$exe" --selftest | grep -v '^bien'
    echo "== velocidad de cada kernel"; "$exe" --speedtest
    echo "== modelo"; "$exe" --model "$model" --info | tail -8
    for p in 512 2048; do echo "== lectura $p, escritura 128"; "$exe" --model "$model" --draft off --bench --pp $p --tg 128 --repeat 3; done
    for b in 0 15 30 45 60; do echo "== escritura con $b bloques"; LIMELLM_BLOCKS=$b "$exe" --model "$model" --draft off --bench --pp 64 --tg 64 --repeat 2; done
    echo "== respuesta"; "$exe" --model "$model" --max-new 128 --prompt '¿Por qué se forman las nubes? Responde en un párrafo.'
    if [[ -n $rival ]]; then
        echo "== llama.cpp"; "$rival" -m "$model" -ngl 99 -p 512,2048 -n 128 -r 3 -fa 1
    fi
    echo "== al acabar"; nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active --format=csv
} 2>&1 | tee "$out"
echo "Resultados en $out"
