# Exact Qwen4 (`qwen4exp`) GGUF LoRA Exporter (Fused `attn_qkv_gate` Spec)

When fine-tuning **Qwen4-35B-A3B** (`general.architecture = qwen4exp`) with HuggingFace PEFT or Unsloth (`gguf_packed=True`), standard `convert_lora_to_gguf.py` conversions frequently fail to load in `llama.cpp` due to two architectural details:

1. **Fused Linear-Attention Input Projection (`blk.L.attn_qkv_gate.weight`)**:
   - In `llama.cpp` GGUF files for `qwen4exp`, the 30 Gated DeltaNet layers fuse `linear_attn.in_proj_qkv` `(8192, 2048)` and `linear_attn.in_proj_z` `(4096, 2048)` into a single `(12288, 2048)` matrix named `blk.{L}.attn_qkv_gate.weight`.
   - Writing separate `attn_qkv` and `attn_gate` adapter tensors fails to initialize against base GGUFs that store the fused weight.
2. **Frozen 20B Engram Table & 256-Expert MoE Router**:
   - Fine-tuning routed MoE 3D tensors or the 20B per-layer N-gram embedding table increases overfitting and breaks adapter portability.

## Exact Block-Diagonal Fusion Math

HarnessDistill targets **10 architecture-safe 2D modules** (250 PEFT modules total across 40 transformer blocks; 38.34M trainable params = 0.192% of stored weights) and exports **440 exact F16 GGUF tensors** (`95.7 MB` at `r=32`):

### 1. Direct 1-to-1 Mapped Tensors
| HuggingFace / Unsloth Module | GGUF Base Tensor | Layers |
| :--- | :--- | :---: |
| `self_attn.{q,k,v,o}_proj` | `blk.{L}.attn_{q,k,v,output}.weight` | 10 Full QSA layers |
| `linear_attn.out_proj` | `blk.{L}.ssm_out.weight` | 30 Gated DeltaNet layers |
| `mlp.shared_expert.{gate,up,down}_proj` | `blk.{L}.ffn_{gate,up,down}_shexp.weight` | All 40 layers |

### 2. Mathematically Exact Fused `attn_qkv_gate` Construction
Given separate PEFT rank-$r$ adapters $(A_{qkv}, B_{qkv})$ and $(A_z, B_z)$ with global scaling $\alpha / r$:

$$
A_{\text{fused}} = \begin{bmatrix} A_{qkv} \\ A_z \end{bmatrix} \in \mathbb{R}^{2r \times 2048}, \qquad
B_{\text{fused}} = 2 \cdot \begin{bmatrix} B_{qkv} & 0 \\ 0 & B_z \end{bmatrix} \in \mathbb{R}^{12288 \times 2r}
$$

Because `llama.cpp` computes the adapter scale per tensor as $\alpha / r_{\text{tensor}}$ and $r_{\text{fused}} = 2r$, multiplying $B_{\text{fused}}$ by `2.0` makes the forward pass algebraically identical:

$$
\frac{\alpha}{2r} \cdot B_{\text{fused}} A_{\text{fused}} x = \frac{\alpha}{r} \begin{bmatrix} B_{qkv} A_{qkv} x \\ B_z A_z x \end{bmatrix}
$$

## Standalone CLI Usage

Convert any Qwen4-35B-A3B PEFT checkpoint directly to a verified `llama.cpp` GGUF adapter:

```bash
harness-distill export-gguf \
  --adapter-dir ./outputs/qwen4-rsi-round1/checkpoint-30 \
  --output-dir ./outputs/gguf_loras \
  --json
```

Verified directly against `llama-server` (`llama-b13146`, CUDA 13.5) with zero tensor mismatches and live hot-swapping via `POST /lora-adapters`.
