# Protocolo de entrenamiento LoRA en GPU Adreno (Termux) — independiente del modelo

**Equipo verificado:** Lenovo Legion Y700 Gen 3 (`TB321FU`, ZUI 18.5.10.036, Android 17), Snapdragon 8 Gen 3, GPU Adreno 750.
**Motor verificado:** `qvac-fabric-llm.cpp` commit `6193b2e` (tag `b9256`), build `build-vk` con `GGML_VULKAN=ON`, `GGML_VULKAN_BUILD_ADRENO_SHADERS=ON` y el parche autónomo `gpu/autonomous_adreno_binary.patch`.
**Convención:** cada afirmación está marcada como **[V]** verificada en campo, **[H]** hipótesis sin probar o **[N]** no soportado.

---

## 1. Qué está soportado y qué no

| Chip | Inferencia | Entrenamiento LoRA | Estado |
|---|---|---|---|
| CPU (6 núcleos grandes, `-t 6`) | **[V]** | **[V]** 0 NaN | Ruta de referencia y respaldo |
| GPU Adreno 750, driver **Qualcomm** | **[V]** | **[V]** solo con el `lm_head` en CPU (activo por defecto en el binario autónomo) | Ruta acelerada (≈20 % menos tiempo en Qwen3.5-4B) |
| GPU Adreno 750, driver **Qualcomm**, `lm_head` en GPU | **[V]** | **[N]** NaN en el 100 % del adaptador | No usar |
| GPU, driver **Turnip** (Mesa) | **[V]** | **[N]** NaN, y `SOFT_MAX` aborta (`impossible to have enough concurrent waves`) | No usar para entrenar |
| NPU Hexagon v75 | **[N]** | **[N]** | SELinux bloquea `/dev/adsprpc-smd` desde Termux (`Permission denied`); además el motor no entrena en Hexagon |

Medición de referencia **[V]** (Qwen3.5-4B Q4_0, 12 pares, `-c/-b/-ub 256`, rank 8, Q+V, 1 época): CPU `20:09`, GPU con `lm_head` en CPU `16:01`. Validación idéntica (`28,57 %`) y pérdida `4,38` frente a `4,40`.

---

## 2. Requisitos

- Termux con `clang`, `cmake`, `python3` (solo librería estándar; Python se usa únicamente en `POST_BUILD`, `auditar_dataset.py` y `gpu/gguf_tools.py`).
- Motor `qvac-fabric-llm.cpp` (`b9256`) compilado en `~/qvac-fabric-llm.cpp/build-vk/bin/` (`llama-finetune-lora`, `llama-completion`, `libggml-vulkan.so`).
- RAM disponible ≥ 4 GiB, cargador conectado (carga bypass recomendada) y pantalla activa durante el entrenamiento.
- Shell `zsh` sin `interactive_comments`: no pegar comentarios `#` en la terminal. Los scripts se ejecutan como archivos `.sh`.

---

## 3. Binario autónomo Adreno **[V]**

`build-vk/bin/libggml-vulkan.so` y `build-vk/bin/llama-finetune-lora` llevan compiladas de fábrica todas las garantías para la Adreno 750, sin depender de `LD_PRELOAD`, variables `GGML_VK_*` ni scripts de validación externos.

**Verificación en campo (Y700 Gen 3):** corrida limpia con `-c 128`, 6 pares, cero variables de entorno y cero scripts wrapper: **`3m 26s`**, `params=917504`, `nan_or_inf=0`, `lora_b_max=0.000181` (comprobado en **`3.7 ms`** dentro de C++), **`LoRA integrity check: PASS`**, **`EXIT=0`**.

### Qué aplica `gpu/autonomous_adreno_binary.patch`

1. **Enlace directo al driver Qualcomm (`ggml/src/ggml-vulkan/CMakeLists.txt` + `gpu/fix_android_runpath.py`):**
   - En Android (`/system/lib64/libvulkan.so`), fija `Vulkan::Vulkan` a `/system/lib64/libvulkan.so` para enlazar `[libvulkan.so]` en lugar de `[libvulkan.so.1]` (Turnip).
   - Un hook `POST_BUILD` ejecuta `fix_android_runpath.py` para reordenar `DT_RUNPATH` dejando `/system/lib64` primero, anulando la ruta relativa `../../usr/lib` que antepone el wrapper `clang` de Termux.
2. **Parches y defaults Qualcomm (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`):**
   - **Parche A:** exige `ctx->device->tiling_threshold > 0` antes de activar `do_tiling` en `ggml_vk_mul_mat_q_f16` (evita `GGML_ASSERT(sum_buffer_sizes(...) < tiling_threshold)` cuando el driver propietario reporta `0`).
   - **Parche B:** si `tiling_threshold == 0` en Qualcomm y no existe `GGML_VK_TILING_DISABLE`, lo fija en `64 MiB` (solo con A hubo `ErrorDeviceLost`).
   - `max_nodes_per_submit = 16` en Qualcomm (sobreescribible con `GGML_VK_MAX_NODES_PER_SUBMIT`).
   - `serialize_submissions = true` en Qualcomm (desactivable explícitamente con `GGML_VK_SERIALIZE_SUBMISSIONS=0`).
3. **Defaults seguros post-parse (`examples/training/finetune-lora.cpp`):**
   - Aplicados **después** de `common_params_parse` para respetar `arg.cpp:2939: GGML_ASSERT(params.n_gpu_layers < 0)`. Todos son sobreescribibles por CLI:
   - `-fit off`, `--no-op-offload`, `-ngl 99`.
   - `-ot output.weight=CPU` vía `LLAMA_ARG_OVERRIDE_TENSOR` (si no se pasó `-ot`/`--override-tensor`).
   - `-c 256` por defecto si no se especifica, sincronizando siempre `n_batch = n_ubatch = n_ctx`.
   - `-t 6 -tb 6` si no se especifican.
   - Piso automático `lr_min = min(1e-6, lr * 0.1)` en `cosine`/`linear` cuando `lr_min <= 0`, y piso `1e-8` en `lora_scheduler_lr_for_step`.
4. **Autoverificación C++ de integridad (`verify_saved_lora_gguf`):**
   - Tras `llama_lora_save_adapter`, relee el `.gguf` con `gguf_init_from_file`, comprueba `std::isfinite` en todos los tensores `F32`/`F16` y verifica `lora_b_max > 0`.
   - Si encuentra cualquier `NaN`/`Inf`, **borra el adaptador corrupto** y termina con `EXIT=2`.
   - Si `lora_b_max == 0` (no recibió gradiente), termina con `EXIT=3`.

### Reconstrucción reproducible desde `qvac-fabric-llm.cpp` (`b9256`)

```sh
cp gpu/fix_android_runpath.py ~/qvac-fabric-llm.cpp/ggml/src/ggml-vulkan/fix_android_runpath.py
git -C ~/qvac-fabric-llm.cpp apply "$(pwd)/gpu/autonomous_adreno_binary.patch"
cmake -B ~/qvac-fabric-llm.cpp/build-vk -S ~/qvac-fabric-llm.cpp \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_VULKAN_BUILD_ADRENO_SHADERS=ON \
  -DGGML_HEXAGON=OFF -DGGML_OPENCL=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF \
  -DVulkan_LIBRARY=/system/lib64/libvulkan.so
cmake --build ~/qvac-fabric-llm.cpp/build-vk --target ggml-vulkan llama-finetune-lora -j6
readelf -d ~/qvac-fabric-llm.cpp/build-vk/bin/libggml-vulkan.so | grep -E "NEEDED|RUNPATH"
```

Debe mostrar `Shared library: [libvulkan.so]` (sin `.1`) y `/system/lib64` como primera entrada de `RUNPATH`.

---

## 4. Flujo de trabajo independiente del modelo

1. **Auditar el dataset JSONL:**
   ```sh
   python3 auditar_dataset.py legacy/dataset_v010.jsonl
   ```
2. **Inspeccionar tensores grandes (opcional, solo lectura):**
   ```sh
   python3 gpu/gguf_tools.py big /ruta/modelo.gguf 128
   ```
3. **Entrenar con `./train.sh` (invoca directo al binario autónomo):**
   ```sh
   ./train.sh /ruta/modelo.gguf /ruta/dataset.jsonl outputs/mi_lora.gguf
   ```
   Variables opcionales: `RANK` (8), `ALPHA` (16), `MODULES` (`attn_q,attn_v`), `LR` (`5e-5`), `EPOCHS` (1), `CTX` (256).
   - **Embeddings atados:** Qwen3.5-4B no tiene tensor `output.weight` en el archivo; usa `token_embd.weight` (`Q6_K`, `497.31 MiB`). Sin embargo, `llama.cpp` asigna el buffer del `lm_head` por el nombre lógico **`output.weight`**, así que mover `token_embd.weight` NO mueve el `lm_head` y produce NaN **[V]**. El binario ya inyecta `output.weight=CPU` automáticamente.
   - **Modelo nuevo:** prueba primero 1 época corta (`CTX=128 EPOCHS=1` con 6 pares). Los modelos distintos de Qwen3.5-4B no están verificados en campo **[H]**. Si el binario devuelve `EXIT=2` (borró el adaptador corrupto), usa CPU puro para ese modelo añadiendo `-ngl 0 -dev none` directamente a `llama-finetune-lora`.
4. **Evaluar con `./eval.sh` (CPU, sin modo interactivo):**
   ```sh
   ./eval.sh /ruta/modelo.gguf outputs/mi_lora.gguf "¿Quién o qué eres exactamente?"
   ```

---

## 5. Reglas invariantes (no romperlas al pasar flags por CLI)

1. Driver Qualcomm (`/system/lib64/libvulkan.so` primero en `DT_RUNPATH`). Nunca Turnip para entrenar **[V]**.
2. `max_nodes_per_submit = 16` y `serialize_submissions = true` en Qualcomm **[V]**. Sin ellos hubo `ErrorDeviceLost`.
3. `-c == -b == -ub`. Si `n_ubatch != n_ctx`, K y V no reciben gradiente y el scheduler de LR calcula mal los pasos **[V]**.
4. `--lr-min > 0` (el binario aplica `min(1e-6, lr * 0.1)` si recibe `<= 0`). Con `0` abortaba `GGML_ASSERT(alpha > 0)` **[V]**.
5. `-fit off`. La GPU Qualcomm reporta ≈15 GiB virtuales con 12 GB físicos **[V]**.
6. En GPU: `-ngl 99 -ot output.weight=CPU --no-op-offload`. Sin `--no-op-offload`, el motor devuelve el `lm_head` a la GPU y vuelven los NaN **[V]**.
7. En CPU: `-ngl 0 -dev none --no-op-offload` **[V]**.
8. **Nunca dar por bueno un entrenamiento solo por la pérdida.** Exigir `LoRA integrity check: PASS` (`nan_or_inf=0` y `lora_b_max > 0`) y una respuesta coherente con `./eval.sh`. Una pérdida normal con `71 %` de NaN ya ocurrió **[V]**.
9. `llama-completion` siempre con `-no-cnv`.

---

## 6. Diagnóstico de fallos conocidos

| Síntoma | Causa | Acción |
|---|---|---|
| `GGML_ASSERT(sum_buffer_sizes(...) < tiling_threshold)` | Falta `gpu/autonomous_adreno_binary.patch` | Sección 3 |
| `arg.cpp:2939: GGML_ASSERT(params.n_gpu_layers < 0)` | Se modificó `params.n_gpu_layers` antes de `common_params_parse` | Mantener defaults post-parse (parche incluido) |
| `vk::Queue::submit: ErrorDeviceLost` | Envíos largos sin serializar o sin `tiling_threshold = 64 MiB` | Reglas 2 y 3; no desactivar `serialize_submissions` |
| `GGML_ASSERT(opt_pars.adamw.alpha > 0.0f)` | `--lr-min 0` | Usar el binario parcheado o pasar `--lr-min 1e-6` |
| `n_ubatch != n_ctx ... K and V projections will not receive gradients` | `-ub` distinto de `-c` | Regla 3 |
| `MESA: error: Compute shader ... workgroup barrier` | Se cargó Mesa Turnip | Regla 1; revisar `DT_RUNPATH` con `readelf -d` |
| Adaptador con NaN (`EXIT=2`, archivo borrado por C++) | `lm_head` en GPU u otro modelo no compatible | No sobrescribir `-ot`; forzar `-ngl 0 -dev none` |
| `lora_b_max=0` (`EXIT=3`) | Sin gradiente | Regla 3; revisar `--lora-modules` |
| `llama-completion` repite `8888...` | Adaptador corrupto | `python3 gpu/gguf_tools.py nan <adaptador>` |
| `llama-cli` entra en modo interactivo `>` | Plantilla y prompt duplican etiquetas | Usar `./eval.sh` (`-no-cnv`) |

---

## 7. Pendiente / líneas abiertas

- **[H]** Causa exacta del NaN del `lm_head` en Vulkan. Sospecha: el peso del `lm_head` (`497.31 MiB`, `Q6_K` en Qwen3.5-4B) supera `maxStorageBufferRange` = `128 MiB`, idéntico en Turnip y Qualcomm. No confirmada: una corrida con logits de `63 MB` también dio NaN.
- Para aislar el operador exacto: compilar una copia aparte con `-DGGML_VULKAN_CHECK_RESULTS=ON` (opción presente en `b9256`) y ejecutar `llama-finetune-lora` con 6 pares.
- **[N]** NPU Hexagon v75: requiere acceso a FastRPC (root o ADB shell) y un backend de entrenamiento Hexagon que `qvac-fabric-llm.cpp` no implementa.

---

## 8. Archivos de `Matrix-GEN3`

| Archivo | Función |
|---|---|
| `plantilla_minima.jinja` | Plantilla ChatML limpia |
| `auditar_dataset.py` | Auditoría léxica/conductual de datasets JSONL |
| `train.sh` | Lanzador directo al binario autónomo `llama-finetune-lora` |
| `eval.sh` | Evaluador directo en CPU (`llama-completion -no-cnv`) |
| `docs/PROTOCOLO_GPU_ENTRENAMIENTO.md` | Este protocolo técnico |
| `gpu/autonomous_adreno_binary.patch` | Parche completo sobre `qvac-fabric-llm.cpp` (`b9256`) |
| `gpu/fix_android_runpath.py` | Hook `POST_BUILD` que deja `/system/lib64` primero en `DT_RUNPATH` |
| `gpu/gguf_tools.py` | Inspector GGUF sin dependencias (`nan`, `lmhead`, `big`, `names`) |
| `legacy/dataset_v010.jsonl` | Dataset limpio de referencia (12 pares, 0 hallazgos) |
