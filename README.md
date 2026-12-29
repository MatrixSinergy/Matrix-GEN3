# Matrix-GEN3

Entorno mínimo y protocolo verificado para entrenamiento **LoRA** autónomo sobre GPU **Adreno 750** en Termux (**Lenovo Legion Y700 Gen 3**, Snapdragon 8 Gen 3), sin variables de entorno ni wrappers complejos.

## Hardware y motor verificados

| Componente | Detalle |
| :--- | :--- |
| Dispositivo | Lenovo Legion Y700 Gen 3 (`TB321FU`, ZUI `18.5.10.036`, Android 17) |
| SoC / GPU | Snapdragon 8 Gen 3 (`SM8650-AB`) / Adreno (TM) 750 |
| Driver Vulkan | Qualcomm propietario (`Build Date: 07/31/26`, `Compiler E031.45.02.43`, `maxStorageBufferRange = 128 MiB`) |
| Motor | `qvac-fabric-llm.cpp` commit `6193b2e` (tag `b9256`), `build-vk` (`GGML_VULKAN=ON`, `GGML_VULKAN_BUILD_ADRENO_SHADERS=ON`) |
| Modelo validado | `qwen3.5-4b-q4_0.gguf` (embeddings atados `token_embd.weight`, `Q6_K`, `497.31 MiB`) |
| Resultado en campo | Binario autónomo (`-c 128`, 6 pares): **`3m 26s`**, `params=917504`, `nan_or_inf=0`, `lora_b_max=0.000181`, **`PASS` (`EXIT=0`)**. Corrida completa (`-c 256`, 12 pares): **`16:01`** GPU vs **`20:09`** CPU (`28.57%` val acc en ambos). |

> **Nota NPU Hexagon v75:** SELinux bloquea `/dev/adsprpc-smd` desde Termux (`untrusted_app_27`) y `qvac-fabric-llm.cpp` no soporta backprop en Hexagon.

## Estructura del repositorio

```text
Matrix-GEN3/
├── .gitignore
├── README.md
├── plantilla_minima.jinja              # Plantilla ChatML limpia (<|im_start|>...<|im_end|>)
├── auditar_dataset.py                  # Auditoría léxica y conductual de datasets JSONL
├── train.sh                            # Llamada directa al binario autónomo llama-finetune-lora
├── eval.sh                             # Evaluación directa en CPU (llama-completion -no-cnv)
├── docs/
│   └── PROTOCOLO_GPU_ENTRENAMIENTO.md  # Protocolo técnico, invariantes y diagnóstico de fallos
├── gpu/
│   ├── autonomous_adreno_binary.patch  # Parche completo sobre qvac-fabric-llm.cpp (b9256)
│   ├── fix_android_runpath.py          # Hook POST_BUILD de CMake (/system/lib64 primero en RUNPATH)
│   └── gguf_tools.py                   # Inspector GGUF sin dependencias (nan, lmhead, big, names)
└── legacy/
    └── dataset_v010.jsonl              # Dataset limpio de humo/referencia (12 pares, 0 hallazgos)
```

## Reconstruir el binario autónomo desde `qvac-fabric-llm.cpp` (`b9256`)

1. Copiar el hook `POST_BUILD` y aplicar el parche:
   ```sh
   cp gpu/fix_android_runpath.py ~/qvac-fabric-llm.cpp/ggml/src/ggml-vulkan/fix_android_runpath.py
   git -C ~/qvac-fabric-llm.cpp apply "$(pwd)/gpu/autonomous_adreno_binary.patch"
   ```
2. Configurar y compilar `ggml-vulkan` y `llama-finetune-lora`:
   ```sh
   cmake -B ~/qvac-fabric-llm.cpp/build-vk -S ~/qvac-fabric-llm.cpp \
     -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_VULKAN_BUILD_ADRENO_SHADERS=ON \
     -DGGML_HEXAGON=OFF -DGGML_OPENCL=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF \
     -DVulkan_LIBRARY=/system/lib64/libvulkan.so
   cmake --build ~/qvac-fabric-llm.cpp/build-vk --target ggml-vulkan llama-finetune-lora -j6
   ```
3. Verificar que `libggml-vulkan.so` enlaza directamente `[libvulkan.so]` (sin `.1`) y `/system/lib64` aparece primero en `RUNPATH`:
   ```sh
   readelf -d ~/qvac-fabric-llm.cpp/build-vk/bin/libggml-vulkan.so | grep -E "NEEDED|RUNPATH"
   ```

## Uso diario

1. **Auditar dataset:**
   ```sh
   python3 auditar_dataset.py legacy/dataset_v010.jsonl
   ```
2. **Entrenar en GPU Adreno** (el binario ya aplica `-fit off`, `--no-op-offload`, `-ngl 99`, `-ot output.weight=CPU`, `n_batch=n_ubatch=n_ctx`, `-t 6`, `lr_min >= 1e-6` y verificación C++ `0 NaN` + `lora_b_max > 0`):
   ```sh
   ./train.sh /storage/emulated/0/Download/qwen3.5-4b-q4_0.gguf legacy/dataset_v010.jsonl outputs/lora.gguf
   ```
   Variables opcionales: `RANK`, `ALPHA`, `MODULES`, `LR`, `EPOCHS`, `CTX`.
   Si un modelo nuevo devuelve `EXIT=2` (`NaN`/`Inf` detectado y adaptador borrado), entrena en CPU añadiendo `-ngl 0 -dev none` al binario.
3. **Evaluar sin bloqueo interactivo:**
   ```sh
   ./eval.sh /storage/emulated/0/Download/qwen3.5-4b-q4_0.gguf outputs/lora.gguf "¿Quién o qué eres exactamente?"
   ```
4. **Inspeccionar cualquier `.gguf`:**
   ```sh
   python3 gpu/gguf_tools.py names /ruta/modelo.gguf
   python3 gpu/gguf_tools.py nan outputs/lora.gguf
   ```

Consulta [`docs/PROTOCOLO_GPU_ENTRENAMIENTO.md`](docs/PROTOCOLO_GPU_ENTRENAMIENTO.md) para el detalle técnico completo y la tabla de fallos conocidos.
