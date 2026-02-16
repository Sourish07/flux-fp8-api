# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Production-ready FP8 image generation API for BFL's Flux model (flux-dev and flux-schnell). Uses custom FP8 matmul quantization (`torch._scaled_mm`) for significant speedups on ADA/Hopper GPUs. Serves images via FastAPI or Gradio UI.

## Commands

### Install dependencies
```bash
pip install -r requirements.txt
```
`torch-cublas-hgemm` is optional (speeds up non-FP8 linear layers); comment it out of requirements.txt if it fails to install.

### Run the API server
```bash
python main.py --config-path configs/config-dev-offload-1-4090.json --port 8088 --host 0.0.0.0
```

### Run the Gradio UI
```bash
python main_gr.py
```

## Architecture

### Pipeline Flow
```
Prompt → FluxPipeline.generate() → CLIP/T5 encoding → Diffusion loop (Flux transformer with F8Linear) → VAE decode → JPEG
```

### Key Files

- **flux_pipeline.py**: `FluxPipeline` — orchestrates the full generation pipeline. Manages multi-device placement, model offloading, torch.compile, and LoRA loading. Entry point: `FluxPipeline.load_pipeline_from_config_path(config_path)`.
- **float8_quantize.py**: `F8Linear` — drop-in `nn.Linear` replacement using FP8 quantization. Uses `torch._scaled_mm()` with adaptive scaling (float8_e4m3fn weights, float8_e5m2 inputs). Falls back to cublas_ops when available.
- **modules/flux_model.py**: `Flux` — the transformer model with double-stream blocks (text+image attention) and single-stream blocks. Includes RoPE, timestep embeddings, and adaptive layer norm modulation.
- **modules/conditioner.py**: `HFEmbedder` — wraps HuggingFace CLIP/T5 text encoders with quantization support (float8, int2/4/8 via quanto/bitsandbytes).
- **modules/autoencoder.py**: `AutoEncoder` — VAE for latent encoding/decoding.
- **lora_loading.py**: LoRA weight loading/unloading with diffusers-to-Flux format conversion. Works with both `F8Linear` and `nn.Linear`.
- **api.py**: FastAPI app with `/generate` and `/lora` endpoints.
- **flux_emphasis.py**: Prompt attention weighting parser — `(text)` for +10%, `(text:2.5)` for explicit weight, `[text]` for -10%.
- **util.py**: `ModelSpec` config dataclass and model loading helpers. JSON config files map to `ModelSpec`.

### Configuration

JSON configs in `configs/` control model paths, device placement, quantization, offloading, and compilation. Key config fields:
- `ckpt_path`, `ae_path`, `text_enc_path`: paths to model checkpoints (must be set per-machine)
- `compile_blocks`/`compile_extras`: torch.compile flags (significant speedup when true)
- `offload_text_encoder`/`offload_vae`/`offload_flow`: CPU offloading for memory-constrained GPUs
- `quantize_modulation`: FP8 quantize modulation layers (saves ~2GB VRAM, reduces precision)
- `quantize_flow_embedder_layers`: FP8 quantize embedder layers (saves ~512MB, larger precision impact)
- `prequantized_flow`: load pre-quantized checkpoint (must match quantization settings used when created)

## Requirements

- ADA or Hopper GPU with FP8 support (RTX 4000+, H100)
- PyTorch with CUDA >= 12.4
- `torch._scaled_mm` must be available
