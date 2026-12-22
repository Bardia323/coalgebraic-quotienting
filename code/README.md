# Running the experiments

Run scripts from the repository root. The recorded runs used an RTX 4080 with 16 GB VRAM. Supply your own weights and calibration inputs. Check each script’s model constants before running. Runs can overwrite results in `out/` and compressed checkpoints in the ComfyUI models directory.

Use a CUDA-enabled PyTorch environment with NumPy, safetensors, transformers, datasets and Pillow. For ComfyUI models, use its Python environment with comfy-kitchen installed. Set `COMFYUI_ROOT` to the absolute path of the checkout. For Qwen runs, set `TOKENIZER_DIR` to a local Qwen3-Embedding-4B tokenizer snapshot.

| Experiment | Entry point and inputs |
| --- | --- |
| Qwen3-4B | [Ablation](coalgebraic_quotient_qwen3_4b.py), [baselines](qwen3_4b_baselines.py), [benchmark](qwen3_4b_sota_benchmark.py) use `models/clip/qwen_3_4b.safetensors` under ComfyUI and download evaluation data. |
| Qwen3-VL-32B | [Layer streaming](coalgebraic_quotient_qwen3vl_32b.py) uses the NVFP4 text encoder. |
| MiniMax H3 | [Adaptive compression](coalgebraic_quotient_h3.py) needs the base model, text encoder, VAE, Turbo LoRA and `input/psychedelic_fractal_tunnel.jpg`. The [ComfyUI patch](comfyui_nonuniform_minimax_h3.patch) supports loading variable block widths. The script saves a checkpoint. The original layer trace is included separately. |
| Flux 2 Klein and SeedVR2 | [FP8](coalgebraic_quotient_flux2.py) and [INT8](coalgebraic_quotient_seedvr2.py) scripts read and write checkpoints under `models/diffusion_models`. |
| 27B negative control | Install `gguf` and set `GGUF_27B_PATH` to the mixed-precision checkpoint for the [synthetic calibration experiment](coalgebraic_quotient_27b_gguf.py). |

Example commands after setup

```sh
python code/coalgebraic_quotient_qwen3_4b.py
python code/qwen3_4b_baselines.py
```

With elan installed, run `lean lean/CoalgebraicQuotienting.lean` from the repository root to check the formalization using Lean 4.14.0.
