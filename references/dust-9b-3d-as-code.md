# Dust 9B & Sand3D (3D-as-Code) Reference

Snapshot: **December 2026**. Focus: structured, multi-part **image/text-to-3D-as-code** generation for **`DecompositionVision`** (named parts, real-world dimensions, articulated joints, and `.glb` export).

---

## 1. Overview & Fit for `DecompositionVision`

**[Dust 9B](https://huggingface.co/Sandflow/dust-research-v1-9b)** (Sandflow AI; [arXiv:2612.20963](https://arxiv.org/abs/2612.20963)) is an open-weights multimodal foundation model post-trained from `Qwen/Qwen3.5-9B`. Rather than outputting a monolithic triangle soup, Dust takes **text or 1–4 photos** and emits a short, deterministic **[Sand3D](https://github.com/Sandflow-ai/sand3d)** Python program built over Blender's `bpy`.

Why it is relevant to our pipeline:
- **Multi-view photo input (`1–4` keyframes):** Directly consumes our `video_pipeline.py` turntable / 360° orbit keyframes (flattened onto a white background via our `u2netp` mask, resized to `w × h ≤ 512²` with sides multiples of 32).
- **Named parts & exploded views:** With `"form":"parts"` and `"joints":true`, Dust outputs discrete named functions/groups (`s3d.group(...)`, `s3d.joint(...)`, `s3d.assembly(...)`) instead of a single exterior shell—matching `DecompositionVision`'s part-labeling and exploded-view model.
- **Standard `.glb` export:** Executing the generated Sand3D script via `bpy` exports directly to **GLB** (plus URDF, USD, IFC), plugging cleanly into `RECON_3D_CMD` and our Three.js `GLTFLoader` overlay.
- **Target domains:** Hard-surface consumer products, tools, electronics, CAD parts, furniture, vehicles, and plants/rocks/terrain. **Not** built for humans, animals, or organic creatures.

---

## 2. Model Family & Benchmarks

All variants use a stock Qwen architecture (no `trust_remote_code` required; supported by `vLLM` and Hugging Face `transformers`). Metrics below are **F-Score@2%**, greedy single run (from the official model cards; frontier comparisons in [sandflow-evals](https://github.com/Sandflow-ai/sandflow-evals)).

| Model | Base Architecture | Recommended GPU VRAM | 3DCodeBench | CADBench | Sand3D-Bench | Weights License |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **[Dust 2B (`Sandflow/dust-research-v1-2b`)](https://huggingface.co/Sandflow/dust-research-v1-2b)** | Qwen3.5-2B | 24 GB | 0.452 | 0.686 | 0.627 | **CC BY-NC 4.0** |
| **[Dust 4B (`Sandflow/dust-research-v1-4b`)](https://huggingface.co/Sandflow/dust-research-v1-4b)** | Qwen3.5-4B | 24 GB | 0.467 | 0.694 | 0.663 | **CC BY-NC 4.0** |
| **[Dust 9B (`Sandflow/dust-research-v1-9b`)](https://huggingface.co/Sandflow/dust-research-v1-9b)** | `Qwen/Qwen3.5-9B` | 40 GB | **0.475** | **0.712** | **0.666** | **CC BY-NC 4.0** |

---

## 3. Licensing & Deployment Constraints

> [!WARNING]
> **Commercial Licensing Boundary:**
> - **Dust model weights (`dust-research-v1-*`)** are licensed under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** (**Non-Commercial**). Use only for R&D / personal prototyping unless a commercial license is obtained from Sandflow.
> - **`sand3d` Python library (`Sandflow-ai/sand3d`)** is licensed under **[Apache 2.0](https://github.com/Sandflow-ai/sand3d/blob/main/LICENSE)** (**Commercial-Safe**).
> - **Commercial-safe path:** You can adopt **`sand3d` (Apache 2.0)** as the 3D-as-code target format and prompt a commercially licensed VLM (e.g., Gemini API) using the single-file [Sand3D API reference](https://sand3d.sandflow.ai/api.html), or fine-tune a commercial-safe base model (`Qwen3.5-9B` itself is Apache 2.0) on permissive datasets.

**Hardware / Local Laptop Note:**
- Unquantized Dust 9B targets a **40 GB VRAM** GPU (`vLLM`, `max_model_len=16384`).
- The current dev laptop (`Intel Core i7-12700H` + `Intel Iris Xe`, no CUDA GPU) cannot run full-precision Dust 9B locally; run inference on a cloud GPU node or quantized community builds (GGUF/MLX on dedicated GPU/Apple Silicon) behind the server's `RECON_3D_CMD` hook.
- **Security:** Dust outputs executable Python. Always run generated Sand3D code inside an isolated container/sandbox with no network or host filesystem access before running `bpy.ops.export_scene.gltf(...)`.

---

## 4. Prompt & Execution Contract

### Input Prompt Format
- **System message:** `You are a Sandflow 3D model.`
- **User message:** compact single-line JSON header (keys in exact order, no spaces, millimetres, Z-up), blank line, then 1–4 `<image>` tokens (`<|vision_start|><|image_pad|><|vision_end|>`) or a text description:

```json
{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":true}
```

- `form`: `"parts"` (one function per named part—best for exploded views) or `"flat"` (single CAD feature tree).
- `joints`: `true` to declare hinges/sliders (`s3d.joint`), `false` for static assemblies.
- Optional sizing: either `bbox` (`{"min":[x,y,z],"max":[x,y,z]}`) **or** `largest_dimension` (mm), not both.
- **Image prep:** Flatten alpha onto a solid white background, resize so `width × height ≤ 512²`, both sides multiples of `32`.

### Runtime Dependencies (Sandboxed Worker)
```sh
pip install bpy==5.2.5 "sand3d @ git+https://github.com/Sandflow-ai/sand3d@v1.7.0"
```

---

## 5. Verified Live Links

- **Dust 9B Model Card:** https://huggingface.co/Sandflow/dust-research-v1-9b
- **Dust 4B Model Card:** https://huggingface.co/Sandflow/dust-research-v1-4b
- **Dust 2B Model Card:** https://huggingface.co/Sandflow/dust-research-v1-2b
- **Dust Hugging Face Collection:** https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9
- **Research Paper (`arXiv:2612.20963`):** https://arxiv.org/abs/2612.20963
- **Project Pages:** [Sandflow Dust](https://sandflow.ai/dust/) · [Sand3D Overview](https://sandflow.ai/sand3d/) · [Sand3D Docs](https://sand3d.sandflow.ai/)
- **Sand3D Library (Apache 2.0):** https://github.com/Sandflow-ai/sand3d
- **Sand3D Datasets Collection:** https://huggingface.co/collections/Sandflow/sand3d-6aec268fbdcd3bc174236168
- **Sand3D Interactive Explorer:** https://huggingface.co/spaces/Sandflow/sand3d-explorer
- **ComfyUI Integration (outputs GLB):** https://github.com/Sandflow-ai/comfyui-dust
- **Benchmarks & Evals:** https://github.com/Sandflow-ai/sandflow-evals

### Citation
```bibtex
@misc{neveu2026dust,
  title         = {Dust: Small Open Models That Write 3D Assets as Code},
  author        = {Neveu, Thibault and Loy, Andrea and Paureau, Lucy and Jusseaux, Ma{\"e}lys and Avezoux, Glenn and Qorchi, Fadwa and Rabot, July},
  year          = {2026},
  eprint        = {2612.20963},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.20963}
}
```
