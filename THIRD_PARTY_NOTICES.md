# Avisos de terceros

## Incluido en el repositorio

| Componente | Ruta | Licencia | Notas |
| --- | --- | --- | --- |
| Tablas de los formatos IQ de ggml | `src/tables.rs` | MIT, "The ggml authors" | Generadas a partir de `ggml-common.h` de llama.cpp, revisión `a1798caa4710c4e0a59bdad63f2e8aae69e1b65f` |
| Formato Strata v1 | `src/strata.rs` | MIT, Strata | Lector escrito para este proyecto a partir de la descripción y el código de [Strata](https://github.com/Niko1221/Strata); no incluye código suyo |
| Expresiones de los pretokenizadores | `src/tokenizer.rs` | MIT, "The ggml authors" | Las mismas reglas que `src/llama-vocab.cpp` de llama.cpp |

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Dependencias de Rust

Se descargan al compilar y quedan enlazadas en el binario. Versiones exactas en `Cargo.lock`.

- MIT o Apache-2.0: anyhow, bit-set, bit-vec, cfg-if, crossbeam-deque, crossbeam-epoch, crossbeam-utils, either, equivalent, half, hashbrown, indexmap, itoa, libc, memmap2, rayon, rayon-core, regex-automata, regex-syntax, serde, serde_core, serde_json
- MIT: fancy-regex, ruzstd, twox-hash, zmij
- Apache-2.0: memo-map, minijinja, minijinja-contrib
- Unlicense o MIT: aho-corasick, memchr
- BSD-2-Clause, Apache-2.0 o MIT: zerocopy
- ISC: libloading
- Zlib: foldhash

## Pesos

Los modelos no están en el repositorio y tienen sus propias condiciones de uso.
