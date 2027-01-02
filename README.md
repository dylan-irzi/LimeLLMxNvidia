# LimeLLMxNvidia

La versión de [LimeLLM](https://github.com/dylan-irzi/LimeLLM) para GPU NVIDIA. La de Orange Pi (RK3588) va aparte, en su propio repositorio.

Motor de inferencia en Rust y CUDA para GPU NVIDIA Pascal (compute 6.1: GTX 1050 a 1080 Ti). Lee modelos GGUF sin convertirlos y también Qwen4-35B-A3B en formato Strata, que no cabe entero en la tarjeta. No usa llama.cpp ni ggml, y para ejecutarlo solo hace falta el driver de NVIDIA.

> **Estado.** Probado en una GTX 1070 portátil (Ubuntu 20.04, driver 570) y en una Quadro RTX 3000.

## Uso

```bash
limellm --selftest                                   # comprueba los kernels en esta GPU
limellm --model modelo.gguf --prompt 'Hola'
limellm --model modelo.gguf --chat                   # conversación, una línea por turno
limellm --model modelo.gguf --info                   # contenido y compatibilidad
limellm --model modelo.gguf --bench --pp 512 --tg 128
```

La respuesta sale por stdout y las métricas, en JSON, por stderr. `limellm --help` muestra el resto de opciones. Si junto a un Gemma 4 hay un GGUF `gemma4-assistant` con «assistant» en el nombre, se usa como borrador; `--draft off` lo desactiva.

Hace falta un driver que admita Pascal (hasta la serie 580) y memoria para los pesos y el contexto. El binario de Linux del paquete necesita glibc 2.30 o posterior (Ubuntu 20.04).

## Qwen4-35B-A3B (Strata) en 8 GB

Ejecuta los packs `.strata` de [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata). En una misma carpeta:

| Archivo | Tamaño | |
| --- | ---: | --- |
| `Qwen4-35B-A3B-Compact.strata` | 11,5 GB | el modelo |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11,5 GB | tabla de n-gramas, imprescindible |
| `tokenizer/` | 13 MB | `tokenizer.json` y `chat_template.jinja` |
| `Qwen4-35B-A3B-MTP.strata` | 0,4 GB | borrador, opcional: se usa si está |

```bash
limellm --model qwen4/Qwen4-35B-A3B-Compact.strata --chat
```

El tronco del modelo (2,2 GB) vive en la GPU. Los 10.240 expertos están en la RAM y los más usados, unos 4.500, también en la GPU; los que faltan se suben por PCIe mientras se calculan los demás. Hacen falta unos 10 GB de RAM libres para los expertos, que quedan fijados, y conviene que sobre para la caché de disco de la tabla.

En la GTX 1070 portátil (i5-6400T, 31 GB de RAM, PCIe 3 x16), en tokens por segundo:

| | Sin borrador | Con borrador |
| --- | ---: | ---: |
| Escritura, explicación en español | 55 | 67 |
| Escritura, código Rust | 51 | 65 |
| Escritura tras 2244 tokens | 49 | 60 |
| Lectura de 2048 | 328 | 307 |

Son respuestas de 250 tokens, una medida de cada una. Con temperatura 0, el texto con borrador y sin él salió idéntico en todas las pruebas. Cargar tarda unos 17 s. La lectura es lo más lento: un texto de 12.500 tokens tarda 47 s, porque cada lote usa casi todos los expertos y hay que subir los que no caben.

Solo se ha probado el pack Compact, y solo en la GTX 1070. Los kernels admiten los ocho códigos de peso de Strata, pero Balanced y Ultra ocupan más y no se han ejecutado. En las respuestas en español aparece a veces alguna errata o una palabra en inglés; puede deberse a los 1,5 bits de muchos expertos, pero no se ha comprobado.

## Compilar

```bash
cargo build --release
```

Basta con Rust: los kernels ya están compilados en `kernels/pascal.ptx` y `kernels/qwen4.ptx`. Solo para cambiarlos hace falta `nvcc` (`python kernels/build.py`). CUDA 13 ya no genera código para Pascal, así que el script compila para `compute_75` sin usar nada posterior a 6.1 y marca el PTX como `sm_61`. El ensamblado final lo hace el driver.

## Qué admite

| | |
| --- | --- |
| Contenedor | GGUF v2 y v3, también en varias partes; Strata v1 para Qwen4 |
| Tensores | Los 35 tipos de la lista de abajo. Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 y F16 se calculan en su formato; los demás se convierten al cargar a Q8_0 o F16, y ocupan más en la GPU que en el archivo |
| Arquitecturas | `gemma4`, `gemma3`, `llama`, `qwen2`, `qwen3`; Qwen4-35B-A3B solo en Strata |
| Tokenizadores | SPM, BPE de Gemma 4 y BPE de bytes con los pretokenizadores más comunes |
| Muestreo | voraz, temperatura, top-k, top-p, min-p |

Cualquier GGUF se puede abrir y examinar con `--info`, pero **no todos los modelos se pueden ejecutar**: una arquitectura que no está en la lista da un error claro. Tampoco hay MoE en GGUF, LoRA, imágenes, audio, RoPE YaRN, reparto entre varias GPU o CPU, ni servidor HTTP.

Tipos: F64, F32, F16, BF16, F8_E4M3, I8, I16, I32, I64, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, Q3_K, Q2_K, Q2_0, Q1_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, TQ1_0, TQ2_0, PTQ1_0, MXFP4 y NVFP4.

## Velocidad

Gemma 4 E2B Q4_0 en una GTX 1070 portátil de 90 W, sin borrador, en tokens por segundo. llama.cpp (`a1798ca`) está compilado para `compute 6.1` con CUDA 12.8 y usa su mejor tamaño de lote (512). Media de dos rondas alternas:

| | LimeLLM | llama.cpp | Ventaja |
| --- | ---: | ---: | ---: |
| Lectura de 512 | 5140 | 4066 | 1,26 |
| Lectura de 2048 | 4666 | 3612 | 1,29 |
| Escritura tras 512 | 93,4 | 70,7 | 1,32 |
| Escritura tras 2048 | 86,2 | 68,4 | 1,26 |

Con el borrador, 132 t/s en una explicación y 174 t/s escribiendo código, frente a 99 sin él. De los 10 ms por token sin borrador, unos 7,5 son leer los pesos: la memoria de la tarjeta es el límite.

En la Quadro RTX 3000:

| | LimeLLM | llama.cpp, código de Pascal | Ventaja |
| --- | ---: | ---: | ---: |
| Lectura de 512 | 6512 | 4680 | 1,39 |
| Lectura de 2048 | 6190 | 4120 | 1,50 |
| Escritura tras 512 | 124,8 | 79,0 | 1,58 |
| Escritura tras 2048 | 117,7 | 77,9 | 1,51 |

La Quadro tiene núcleos tensoriales y una GTX 1070 no. Para comparar lo que se ejecutaría en la 1070, llama.cpp (`a1798ca`) se compiló forzando sus ramas de `compute 6.1`. Con los núcleos tensoriales activados (llama-server de LM Studio), en esta GPU llama.cpp lee más rápido los textos largos (7100 frente a 5970) y LimeLLM escribe más rápido (116 a 133 frente a 98 a 102).

Con el borrador, la escritura llegó a 167 t/s en una respuesta corta. Depende del texto.

## Comprobaciones

| Qué | Cómo | Resultado |
| --- | --- | --- |
| Kernels frente a un cálculo de referencia en CPU | `limellm --selftest` | 66 de 66 y 152 de 152 de Strata, en la GTX 1070 y en la Quadro |
| Tipos de tensor frente a gguf-py | `tools/check_formats.py` | 35 de 35, idénticos |
| Tokenizadores frente a los casos de llama.cpp | `tools/check_formats.py` | 14 vocabularios; falta el de BERT |
| Logits frente a llama.cpp, modelos pequeños con pesos al azar | `tools/check_models.py` | F16: error de 0,05 % o menos; cuantizados: error parecido al de llama.cpp |
| Gemma 4 E2B frente a llama-server | `tools/llama_ref.py` | primer token igual en 6 de 6 peticiones; el texto coincide entero en 2 de 6 y en el resto se separa más adelante |
| Qwen4 Compact frente a una referencia propia en PyTorch, en coma flotante (no incluida) | 91 posiciones de un texto | mismo token más probable en 88; KL media 0,009; perplejidad 16,7 frente a 16,9 |
| Selección de la atención de Qwen4 por encima de 2048 tokens | 2200 tokens, 4 primeras capas | error de 0,5 %, igual que por debajo |

`llama`, `qwen2` y `qwen3` solo se han comprobado con esos modelos de pesos al azar, no con uno real.

## Cómo escribe rápido

- Al escribir, todo el grafo va en un único lanzamiento cooperativo: los bloques siguen vivos y se sincronizan entre operaciones con una barrera propia, en lugar de unos 490 lanzamientos por token. Solo en Turing y posteriores: en la GTX 1070 caben menos bloques a la vez y lanzar los kernels uno a uno es un 5 % más rápido.
- Las matrices que comparten entrada (Q, K y V; puerta y subida) se calculan juntas.
- Las matrices con pocas filas se reparten también por columnas, para que no haya bloques esperando.
- Al leer, las capas que reutilizan la KV de otras solo procesan la última fila.

`LIMELLM_BLOCKS=N` fija los bloques del lanzamiento único (0 lo desactiva). `LIMELLM_PROFILE=N` mide cada kernel y `LIMELLM_PROFILE=0`, cada operación del programa.

## Probar en el servidor

```bash
bash tools/server.sh modelo.gguf [ruta/a/llama-bench]
```

Para medir llama.cpp en una GTX 1070 hay que compilarlo con CUDA 12, la última versión que genera código para Pascal:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 && cmake --build build -j --target llama-bench
```

Licencia MIT. Avisos de terceros en `THIRD_PARTY_NOTICES.md`.
