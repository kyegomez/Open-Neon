"""
Open-Neon: Single-file PyTorch implementation of an open Gemini 4 Neon-inspired architecture.

Combines:
  1. Gemma 4 hybrid attention backbone:
       - 5:1 local sliding-window to global full-attention layers (final layer always global)
       - Standard RoPE (theta=10k) on local layers, Proportional RoPE (p-RoPE, theta=1M, p=0.25) on global layers
       - QK-Norm (q_norm, k_norm, scale-free v_norm) with unity attention scaling
       - K=V sharing on global layers (reusing Key projection as Value with scale-free v_norm)
       - Sandwich RMSNorm (pre-norm and post-norm)
  2. Sparse Mixture-of-Experts (MoE):
       - Routed GeGLU experts (e.g. 128 total, top-8 active) + always-active shared GeGLU expert
       - Switch-style load-balancing auxiliary loss
  3. Attention Residuals (AttnRes / Block AttnRes):
       - Depth-wise softmax attention over preceding layer/block representations via learned pseudo-queries
       - Supports both Block AttnRes (O(N*d) memory) and Full AttnRes (O(L*d) memory)
  4. Gemma 4 Multi-Token Prediction (MTP) Drafter:
       - 4-layer Transformer (3 local + 1 global) with separate embedder
       - Cross-attends directly to the main model's KV cache (zero MTP prefill, arbitrary draft length)
       - Optional Efficient Clustered Top-K Decoding head (reduces d x 262k matmul to d x 4096)
  5. Optional Unified Encoder-Free Multimodality (Gemma 4 12B Unified style):
       - Drops separate ViT / Conformer encoders entirely
       - Projects raw 48x48 RGB image patches directly into embedding space + factorized 2D X/Y pos embeddings
       - Projects raw 16kHz 40ms audio waveform frames directly into embedding space
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass
class NeonConfig:
    # Vocabulary & Embeddings
    vocab_size: int = 262_144
    dim: int = 2816
    tie_word_embeddings: bool = True
    final_logit_softcap: Optional[float] = 30.0
    rms_norm_eps: float = 1e-6

    # Backbone Depth & Hybrid Attention (Gemma 4)
    depth: int = 30
    global_layer_every: int = 6  # 5 local : 1 global; last layer is always global
    sliding_window_size: int = 1024

    num_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 256

    num_global_kv_heads: int = 4
    global_head_dim: int = 512
    global_k_eq_v: bool = True  # Reuse Key projection as Value on global layers

    # Dual RoPE: Standard RoPE (local) & Proportional RoPE / p-RoPE (global)
    local_rope_theta: float = 10_000.0
    global_rope_theta: float = 1_000_000.0
    global_partial_rotary_factor: float = 0.25  # First 25% rotated, remaining 75% NoPE

    # QK-Norm (Gemma 4 omits 1/sqrt(d) scaling when QK-Norm is enabled)
    qk_norm: bool = True

    # Sparse Mixture-of-Experts (Gemma 4 26B-A4B / Gemini 4 Neon style)
    num_experts: int = 128
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    moe_intermediate_dim: int = 704
    shared_intermediate_dim: int = 2112
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.01

    # Attention Residuals (Moonshot / Kimi AttnRes)
    attn_res_mode: Literal["block", "full"] = "block"
    attn_res_num_blocks: int = 6  # Used when attn_res_mode == "block"

    # Gemma 4 Multi-Token Prediction (MTP) Drafter
    use_mtp: bool = True
    mtp_dim: int = 1024  # 1024 for 26B-A4B / 31B; 256 for E2B / E4B
    mtp_depth: int = 4  # 3 local + 1 global
    mtp_num_heads: int = 8
    mtp_num_kv_heads: int = 4
    mtp_head_dim: int = 128
    mtp_intermediate_dim: int = 2816
    mtp_sliding_window_size: int = 256
    mtp_loss_weight: float = 0.3

    # Efficient Clustered Top-K MTP Decoding (reduces d x vocab -> d x (top_k * cluster_size))
    mtp_use_clustered_head: bool = False
    mtp_num_clusters: int = 1024
    mtp_cluster_top_k: int = 16  # 16 * 256 = 4096 candidates for 262,144 vocab

    # Optional Unified Encoder-Free Multimodality (Gemma 4 12B Unified style)
    use_multimodal: bool = False
    image_patch_size: int = 48
    image_channels: int = 3
    image_max_grid_size: int = 64
    audio_frame_samples: int = 640  # 40ms at 16 kHz
    audio_hop_samples: Optional[int] = (
        None  # Defaults to audio_frame_samples (non-overlapping)
    )
    image_token_id: Optional[int] = None
    audio_token_id: Optional[int] = None

    def is_global_layer(self, layer_idx: int) -> bool:
        if layer_idx == self.depth - 1:
            return True
        return (layer_idx + 1) % self.global_layer_every == 0

    @classmethod
    def small(cls) -> "NeonConfig":
        """Compact configuration for fast local testing and experimentation."""
        return cls(
            vocab_size=8192,
            dim=256,
            depth=6,
            global_layer_every=3,
            sliding_window_size=64,
            num_heads=8,
            num_kv_heads=4,
            head_dim=32,
            num_global_kv_heads=2,
            global_head_dim=64,
            num_experts=16,
            num_experts_per_tok=4,
            num_shared_experts=1,
            moe_intermediate_dim=128,
            shared_intermediate_dim=256,
            attn_res_mode="block",
            attn_res_num_blocks=3,
            use_mtp=True,
            mtp_dim=128,
            mtp_depth=4,
            mtp_num_heads=4,
            mtp_num_kv_heads=2,
            mtp_head_dim=32,
            mtp_intermediate_dim=256,
            mtp_sliding_window_size=32,
            mtp_use_clustered_head=False,
            mtp_num_clusters=64,
            mtp_cluster_top_k=8,
            use_multimodal=False,
            image_patch_size=16,
            image_max_grid_size=32,
            audio_frame_samples=640,
        )


# -----------------------------------------------------------------------------
# Normalization & Positional Embeddings (RMSNorm, RoPE, Proportional p-RoPE)
# -----------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with optional learnable scale."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(
            x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        if self.weight is not None:
            normed = normed * self.weight.float()
        return normed.to(dtype)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding supporting both:
      - Standard RoPE (partial_rotary_factor = 1.0) for local sliding-window layers
      - Proportional RoPE / p-RoPE (partial_rotary_factor = 0.25) for global layers,
        where the trailing (1 - p) fraction of dimensions remain unrotated (NoPE).
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        # Ensure even rotary_dim
        self.rotary_dim = max(2, self.rotary_dim - (self.rotary_dim % 2))

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: Tensor, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        # positions: (..., seq_len)
        freqs = torch.einsum("...i,j->...ij", positions.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embedding to the leading rotary_dim slice of x; leave tail as NoPE."""
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    # Broadcast cos/sin over heads: (B, 1, T, rotary_dim) or (1, 1, T, rotary_dim)
    while cos.ndim < x_rot.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat([x_rot, x_pass], dim=-1)


# -----------------------------------------------------------------------------
# Attention Residuals (Full AttnRes & Block AttnRes)
# -----------------------------------------------------------------------------


class AttentionResidual(nn.Module):
    """
    Depth-wise Attention Residual (Moonshot / Kimi AttnRes).

    Computes a softmax-weighted aggregation over preceding layer/block representations
    using a learned per-sublayer pseudo-query vector w_l:
        alpha_{i -> l} = softmax_i( w_l^T RMSNorm(v_i) )
        h_l            = sum_i alpha_{i -> l} v_i
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # Zero-init pseudo-query so initial weights are uniform across depth
        self.query = nn.Parameter(torch.zeros(dim))
        self.key_norm = RMSNorm(dim, eps=eps)

    def forward(self, states: List[Tensor]) -> Tensor:
        # states: list of N tensors, each (B, T, D)
        if len(states) == 1:
            return states[0]

        # Stack along depth axis: (N, B, T, D)
        values = torch.stack(states, dim=0)
        keys = self.key_norm(values)
        logits = torch.einsum("d,nbtd->nbt", self.query, keys)
        weights = F.softmax(logits.float(), dim=0).to(values.dtype)
        return torch.einsum("nbt,nbtd->btd", weights, values)


class BlockAttnResState:
    """
    Tracks historical representations for either Full AttnRes or Block AttnRes.

    In Full AttnRes:
      Every sublayer output is appended individually to the history bank.
    In Block AttnRes:
      Completed block sums [b_0, b_1, ..., b_{n-1}] are stored, while sublayers
      within the active block accumulate into a running partial sum b_n^{(i)}.
    """

    def __init__(
        self,
        initial_state: Tensor,
        mode: Literal["block", "full"] = "block",
        sublayers_per_block: int = 10,
    ):
        self.mode = mode
        self.sublayers_per_block = max(1, sublayers_per_block)
        self.blocks: List[Tensor] = [initial_state]
        self.partial_sum: Optional[Tensor] = None
        self.in_block_count: int = 0

    def get_candidates(self) -> List[Tensor]:
        if self.mode == "full" or self.partial_sum is None:
            return self.blocks
        return [*self.blocks, self.partial_sum]

    def update(self, sublayer_out: Tensor) -> None:
        if self.mode == "full":
            self.blocks.append(sublayer_out)
            return

        if self.partial_sum is None:
            self.partial_sum = sublayer_out
        else:
            self.partial_sum = self.partial_sum + sublayer_out

        self.in_block_count += 1
        if self.in_block_count >= self.sublayers_per_block:
            self.blocks.append(self.partial_sum)
            self.partial_sum = None
            self.in_block_count = 0


# -----------------------------------------------------------------------------
# Gemma 4 Hybrid Attention (Local Sliding-Window & Global K=V + p-RoPE)
# -----------------------------------------------------------------------------


def _build_causal_mask(
    q_len: int,
    kv_len: int,
    device: torch.device,
    sliding_window: Optional[int] = None,
    past_len: int = 0,
) -> Tensor:
    """Boolean mask where True means attention is ALLOWED."""
    q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    k_pos = torch.arange(kv_len, device=device)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & ((q_pos - k_pos) < sliding_window)
    return mask


class Gemma4Attention(nn.Module):
    """
    Gemma 4 Grouped-Query Attention with:
      - Local sliding-window attention (standard RoPE) or Global attention (p-RoPE)
      - QK-Norm (q_norm, k_norm) and scale-free v_norm; unity attention scaling
      - Optional K=V sharing on global layers (reuses K projection before RoPE as V)
    """

    def __init__(self, config: NeonConfig, is_global: bool):
        super().__init__()
        self.is_global = is_global
        self.num_heads = config.num_heads
        self.num_kv_heads = (
            config.num_global_kv_heads if is_global else config.num_kv_heads
        )
        self.head_dim = config.global_head_dim if is_global else config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = None if is_global else config.sliding_window_size
        self.k_eq_v = is_global and config.global_k_eq_v
        self.qk_norm = config.qk_norm
        # Gemma 4 omits 1/sqrt(d) scaling when QK-Norm is active
        self.scale = 1.0 if self.qk_norm else (self.head_dim**-0.5)

        self.q_proj = nn.Linear(config.dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            config.dim, self.num_kv_heads * self.head_dim, bias=False
        )
        if not self.k_eq_v:
            self.v_proj = nn.Linear(
                config.dim, self.num_kv_heads * self.head_dim, bias=False
            )
        else:
            self.v_proj = None
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.dim, bias=False)

        if self.qk_norm:
            self.q_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True
            )
            self.k_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True
            )
            # Scale-free value normalization (no learned affine weight)
            self.v_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=False
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()

        self.rotary = RotaryEmbedding(
            head_dim=self.head_dim,
            base=config.global_rope_theta if is_global else config.local_rope_theta,
            partial_rotary_factor=(
                config.global_partial_rotary_factor if is_global else 1.0
            ),
        )

    def forward(
        self,
        x: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        B, T, _ = x.shape
        past_len = past_kv[0].shape[2] if past_kv is not None else 0

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k_raw = (
            self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )
        if self.k_eq_v:
            # Global K=V sharing: reuse pre-norm, pre-RoPE K projection as V
            v_raw = k_raw
        else:
            v_raw = (
                self.v_proj(x)
                .view(B, T, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )

        q = self.q_norm(q)
        k = self.k_norm(k_raw)
        v = self.v_norm(v_raw)

        positions = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(0)
        cos, sin = self.rotary(positions, dtype=q.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        # Expand KV heads for GQA
        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)

        kv_len = k.shape[2]
        attn_mask = _build_causal_mask(
            q_len=T,
            kv_len=kv_len,
            device=x.device,
            sliding_window=self.sliding_window,
            past_len=past_len,
        )

        out = F.scaled_dot_product_attention(
            q,
            k_rep,
            v_rep,
            attn_mask=attn_mask,
            scale=self.scale,
        )
        out = (
            out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        )
        return self.o_proj(out), present_kv


# -----------------------------------------------------------------------------
# Feed-Forward (GeGLU) & Sparse Mixture-of-Experts (MoE)
# -----------------------------------------------------------------------------


class GeGLUFFN(nn.Module):
    """Gated GELU Feed-Forward Network (Gemma standard)."""

    def __init__(self, dim: int, intermediate_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(
            F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x)
        )


class SparseMoE(nn.Module):
    """
    Sparse Mixture-of-Experts block with:
      - Top-k routed GeGLU experts (e.g. 128 total, 8 active per token)
      - Always-active shared GeGLU expert branch
      - Switch-style load-balancing auxiliary loss
    """

    def __init__(self, config: NeonConfig):
        super().__init__()
        self.dim = config.dim
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        self.router = nn.Linear(config.dim, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                GeGLUFFN(config.dim, config.moe_intermediate_dim)
                for _ in range(config.num_experts)
            ]
        )

        if config.num_shared_experts > 0:
            self.shared_expert: Optional[nn.Module] = GeGLUFFN(
                config.dim,
                config.shared_intermediate_dim * config.num_shared_experts,
            )
        else:
            self.shared_expert = None

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        num_tokens = x_flat.shape[0]

        router_logits = self.router(x_flat)  # (N, E)
        router_probs = F.softmax(router_logits.float(), dim=-1)

        topk_weights, topk_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )  # (N, K)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-9
            )
        topk_weights = topk_weights.to(x.dtype)

        # Load-balancing auxiliary loss: E * sum_e (f_e * P_e), with sum_e(f_e) == 1
        one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).float()
        tokens_per_expert = one_hot.mean(dim=(0, 1))  # (E,)
        router_prob_per_expert = router_probs.mean(dim=0)  # (E,)
        aux_loss = self.num_experts * torch.sum(
            tokens_per_expert * router_prob_per_expert
        )

        # Dispatch tokens to selected experts
        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_mask, slot_mask = torch.where(topk_indices == expert_idx)
            if token_mask.numel() == 0:
                continue
            expert_in = x_flat[token_mask]
            expert_out = expert(expert_in)
            weights = topk_weights[token_mask, slot_mask].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, expert_out * weights)

        out = routed_out.view(B, T, D)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)

        return out, aux_loss


# -----------------------------------------------------------------------------
# Transformer Layer (Gemma 4 Sandwich Norm + Attention Residuals + Sparse MoE)
# -----------------------------------------------------------------------------


class NeonDecoderLayer(nn.Module):
    """
    Single Open-Neon decoder layer:
      - Pre-Attention AttentionResidual -> Pre-Norm -> Gemma4Attention -> Post-Norm -> state update
      - Pre-MoE AttentionResidual       -> Pre-Norm -> SparseMoE       -> Post-Norm -> state update
    """

    def __init__(self, config: NeonConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_global = config.is_global_layer(layer_idx)

        self.attn_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.pre_attn_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.attn = Gemma4Attention(config, is_global=self.is_global)
        self.post_attn_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

        self.moe_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.pre_moe_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.moe = SparseMoE(config)
        self.post_moe_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    def forward(
        self,
        res_state: BlockAttnResState,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tuple[Tensor, Tensor], Tensor]:
        # 1. Attention sublayer with Attention Residual + Sandwich Norm
        h_attn = self.attn_res(res_state.get_candidates())
        attn_out, present_kv = self.attn(self.pre_attn_norm(h_attn), past_kv=past_kv)
        res_state.update(self.post_attn_norm(attn_out))

        # 2. Sparse MoE sublayer with Attention Residual + Sandwich Norm
        h_moe = self.moe_res(res_state.get_candidates())
        moe_out, aux_loss = self.moe(self.pre_moe_norm(h_moe))
        res_state.update(self.post_moe_norm(moe_out))

        return present_kv, aux_loss


# -----------------------------------------------------------------------------
# Gemma 4 Multi-Token Prediction (MTP) Drafter (Section 2.6)
# -----------------------------------------------------------------------------


class MTPTransformerBlock(nn.Module):
    """
    Single MTP Drafter layer:
      1. Causal self-attention over drafted tokens (local sliding-window or global)
      2. Cross-attention to the main model's KV cache (eliminates MTP prefill)
      3. GeGLU feed-forward network
    """

    def __init__(
        self,
        config: NeonConfig,
        is_global: bool,
        main_kv_heads: int,
        main_head_dim: int,
    ):
        super().__init__()
        self.is_global = is_global
        self.dim = config.mtp_dim
        self.num_heads = config.mtp_num_heads
        self.num_kv_heads = config.mtp_num_kv_heads
        self.head_dim = config.mtp_head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = None if is_global else config.mtp_sliding_window_size
        self.scale = 1.0 if config.qk_norm else (self.head_dim**-0.5)

        # Self-attention
        self.pre_self_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(self.dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.dim, bias=False)
        self.post_self_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)

        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.v_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, elementwise_affine=False
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()

        self.rotary = RotaryEmbedding(
            head_dim=self.head_dim,
            base=config.global_rope_theta if is_global else config.local_rope_theta,
            partial_rotary_factor=(
                config.global_partial_rotary_factor if is_global else 1.0
            ),
        )

        # Cross-attention to main model's KV cache
        self.pre_cross_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.cross_q_proj = nn.Linear(
            self.dim, self.num_heads * self.head_dim, bias=False
        )
        # Lightweight projection aligning main model KVs to MTP KV space
        main_kv_dim = main_kv_heads * main_head_dim
        self.cross_k_proj = nn.Linear(
            main_kv_dim, self.num_kv_heads * self.head_dim, bias=False
        )
        self.cross_v_proj = nn.Linear(
            main_kv_dim, self.num_kv_heads * self.head_dim, bias=False
        )
        self.cross_o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.dim, bias=False
        )
        self.post_cross_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)

        if config.qk_norm:
            self.cross_q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.cross_k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.cross_q_norm = nn.Identity()
            self.cross_k_norm = nn.Identity()

        # FFN
        self.pre_ffn_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.ffn = GeGLUFFN(self.dim, config.mtp_intermediate_dim)
        self.post_ffn_norm = RMSNorm(self.dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: Tensor,
        main_kv: Tuple[Tensor, Tensor],
        past_self_kv: Optional[Tuple[Tensor, Tensor]] = None,
        cross_attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        B, T, _ = x.shape
        past_len = past_self_kv[0].shape[2] if past_self_kv is not None else 0

        # 1. Causal self-attention over drafted tokens
        h = self.pre_self_norm(x)
        q = self.q_norm(
            self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        )
        k = self.k_norm(
            self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )
        v = self.v_norm(
            self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        )

        positions = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(0)
        cos, sin = self.rotary(positions, dtype=q.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if past_self_kv is not None:
            k = torch.cat([past_self_kv[0], k], dim=2)
            v = torch.cat([past_self_kv[1], v], dim=2)
        present_self_kv = (k, v)

        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)
        self_mask = _build_causal_mask(
            q_len=T,
            kv_len=k.shape[2],
            device=x.device,
            sliding_window=self.sliding_window,
            past_len=past_len,
        )
        self_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=self_mask, scale=self.scale
        )
        self_out = (
            self_out.transpose(1, 2)
            .contiguous()
            .view(B, T, self.num_heads * self.head_dim)
        )
        x = x + self.post_self_norm(self.o_proj(self_out))

        # 2. Cross-attention to the main model's KV cache
        h_c = self.pre_cross_norm(x)
        main_k, main_v = main_kv  # (B, H_main, S, D_main)
        S = main_k.shape[2]
        main_k_flat = main_k.transpose(1, 2).contiguous().view(B, S, -1)
        main_v_flat = main_v.transpose(1, 2).contiguous().view(B, S, -1)

        cq = self.cross_q_norm(
            self.cross_q_proj(h_c)
            .view(B, T, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        ck = self.cross_k_norm(
            self.cross_k_proj(main_k_flat)
            .view(B, S, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        cv = (
            self.cross_v_proj(main_v_flat)
            .view(B, S, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        ck_rep = ck.repeat_interleave(self.num_kv_groups, dim=1)
        cv_rep = cv.repeat_interleave(self.num_kv_groups, dim=1)
        cross_out = F.scaled_dot_product_attention(
            cq,
            ck_rep,
            cv_rep,
            attn_mask=cross_attn_mask,
            scale=self.scale,
        )
        cross_out = (
            cross_out.transpose(1, 2)
            .contiguous()
            .view(B, T, self.num_heads * self.head_dim)
        )
        x = x + self.post_cross_norm(self.cross_o_proj(cross_out))

        # 3. GeGLU FFN
        x = x + self.post_ffn_norm(self.ffn(self.pre_ffn_norm(x)))
        return x, present_self_kv


class ClusteredVocabHead(nn.Module):
    """
    Efficient MTP Decoding head (Gemma 4 Section 2.6):
    Replaces full d x V projection with a two-stage top-k cluster lookup,
    reducing final matmul from d x 262,144 to d x (top_k * cluster_size) (e.g. d x 4096).
    """

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        num_clusters: int = 1024,
        top_k: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.num_clusters = min(num_clusters, vocab_size)
        self.top_k = min(top_k, self.num_clusters)
        self.cluster_size = math.ceil(vocab_size / self.num_clusters)
        self.padded_vocab = self.num_clusters * self.cluster_size

        # Cluster centroid router: (dim -> num_clusters)
        self.cluster_proj = nn.Linear(dim, self.num_clusters, bias=False)
        # Token projection table stored as (padded_vocab, dim) for fast cluster gathering
        self.token_weight = nn.Parameter(torch.empty(self.padded_vocab, dim))
        nn.init.normal_(self.token_weight, mean=0.0, std=dim**-0.5)

    def forward(
        self, x: Tensor, full_logits: bool = False
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            x: (B, T, D)
            full_logits: if True (e.g. training), compute dense logits over full vocab.
                         if False (efficient decoding), evaluate only top-k clusters.
        Returns:
            If full_logits: (logits [B, T, V], None)
            Else: (candidate_logits [B, T, K*C], candidate_token_ids [B, T, K*C])
        """
        if full_logits:
            logits = F.linear(x, self.token_weight[: self.vocab_size])
            return logits, None

        B, T, D = x.shape
        cluster_scores = self.cluster_proj(x)  # (B, T, num_clusters)
        _, top_clusters = torch.topk(cluster_scores, self.top_k, dim=-1)  # (B, T, K)

        # Build candidate token IDs for the selected clusters: (B, T, K * cluster_size)
        offsets = torch.arange(self.cluster_size, device=x.device)
        cand_ids = (top_clusters.unsqueeze(-1) * self.cluster_size + offsets).view(
            B, T, -1
        )

        # Gather weights only for selected candidates: (B, T, K*C, D)
        cand_weights = self.token_weight[cand_ids]
        cand_logits = torch.einsum("btd,btcd->btc", x, cand_weights)

        # Mask out any padded token IDs >= vocab_size
        cand_logits = cand_logits.masked_fill(
            cand_ids >= self.vocab_size, float("-inf")
        )
        return cand_logits, cand_ids


class MTPDrafter(nn.Module):
    """
    Gemma 4 Multi-Token Prediction (MTP) Drafter (Section 2.6):
      - Takes previous step's last-layer hidden states from the main model + token embeddings
      - Separate embedder + 4-layer Transformer (3 local, 1 global)
      - Cross-attends to the main model's KV cache (no MTP prefill; arbitrary draft length)
      - Supports both standard LM head and Efficient Clustered Top-K Decoding head
    """

    def __init__(self, config: NeonConfig):
        super().__init__()
        self.config = config
        self.mtp_dim = config.mtp_dim
        self.depth = config.mtp_depth

        # Separate embedder for MTP head
        self.embed_tokens = nn.Embedding(config.vocab_size, config.mtp_dim)
        self.hidden_proj = nn.Linear(config.dim, config.mtp_dim, bias=False)
        self.embed_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)
        self.hidden_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)
        self.fusion_proj = nn.Linear(config.mtp_dim * 2, config.mtp_dim, bias=False)

        # Main model's final layer is always global
        main_kv_heads = config.num_global_kv_heads
        main_head_dim = config.global_head_dim

        # 3 local + 1 global attention layers (last layer global)
        self.layers = nn.ModuleList(
            [
                MTPTransformerBlock(
                    config=config,
                    is_global=(i == config.mtp_depth - 1),
                    main_kv_heads=main_kv_heads,
                    main_head_dim=main_head_dim,
                )
                for i in range(config.mtp_depth)
            ]
        )
        self.final_norm = RMSNorm(config.mtp_dim, eps=config.rms_norm_eps)

        self.use_clustered_head = config.mtp_use_clustered_head
        if self.use_clustered_head:
            self.clustered_head = ClusteredVocabHead(
                dim=config.mtp_dim,
                vocab_size=config.vocab_size,
                num_clusters=config.mtp_num_clusters,
                top_k=config.mtp_cluster_top_k,
            )
            self.lm_head = None
        else:
            self.clustered_head = None
            self.lm_head = nn.Linear(config.mtp_dim, config.vocab_size, bias=False)

    def _fuse_inputs(
        self,
        prev_hidden: Tensor,
        token_ids: Tensor,
        valid_token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        tok_emb = self.embed_norm(self.embed_tokens(token_ids))
        if valid_token_mask is not None:
            tok_emb = tok_emb * valid_token_mask.unsqueeze(-1).to(tok_emb.dtype)
        h_proj = self.hidden_norm(self.hidden_proj(prev_hidden))
        return self.fusion_proj(torch.cat([tok_emb, h_proj], dim=-1))

    def forward(
        self,
        main_hidden_states: Tensor,
        next_token_ids: Tensor,
        main_last_kv: Tuple[Tensor, Tensor],
        past_len: int = 0,
        valid_token_mask: Optional[Tensor] = None,
        return_cluster_scores: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """
        Training forward pass (1-step MTP shift aligned across the sequence).

        Args:
            main_hidden_states: (B, T, D_main) last-layer activations from main model
            next_token_ids:     (B, T) token IDs at position t+1 (aligned with h_t)
            main_last_kv:       (K, V) from main model's final global layer, seq len past_len + T
            past_len:           number of cached prefix tokens preceding main_hidden_states
            return_cluster_scores: if True, also return cluster router scores (or None)
        Returns:
            logits: (B, T, vocab_size) predicting token t+2 at each position t,
                    or (logits, cluster_scores) when return_cluster_scores=True
        """
        B, T, _ = main_hidden_states.shape
        x = self._fuse_inputs(
            main_hidden_states, next_token_ids, valid_token_mask=valid_token_mask
        )

        # Causal cross-attention mask: MTP position t attends to main KV positions <= past_len + t
        cross_mask = _build_causal_mask(
            q_len=T,
            kv_len=main_last_kv[0].shape[2],
            device=x.device,
            past_len=past_len,
        )

        for layer in self.layers:
            x, _ = layer(
                x, main_kv=main_last_kv, past_self_kv=None, cross_attn_mask=cross_mask
            )

        x = self.final_norm(x)
        cluster_scores: Optional[Tensor] = None
        if self.use_clustered_head:
            logits, _ = self.clustered_head(x, full_logits=True)
            if return_cluster_scores:
                cluster_scores = self.clustered_head.cluster_proj(x)
        else:
            logits = self.lm_head(x)

        if self.config.final_logit_softcap is not None:
            cap = self.config.final_logit_softcap
            logits = torch.tanh(logits / cap) * cap
        if return_cluster_scores:
            return logits, cluster_scores
        return logits

    @torch.no_grad()
    def draft(
        self,
        last_hidden: Tensor,
        first_token: Tensor,
        main_last_kv: Tuple[Tensor, Tensor],
        draft_len: int = 4,
    ) -> Tuple[Tensor, List[Tensor]]:
        """
        Autoregressively draft `draft_len` future tokens with zero MTP prefill,
        cross-attending to the main model's KV cache.

        Args:
            last_hidden:  (B, 1, D_main) main model's last-layer hidden state at step t
            first_token:  (B, 1) token sampled by main model at step t+1
            main_last_kv: (K, V) from main model's final global layer
            draft_len:    number of future tokens to draft sequentially
        Returns:
            draft_tokens: (B, draft_len) drafted token IDs
            step_logits:  list of length `draft_len` containing logits per draft step
        """
        if draft_len < 0:
            raise ValueError(f"draft_len must be non-negative, got {draft_len}.")
        if draft_len == 0:
            empty = torch.empty(
                (last_hidden.shape[0], 0),
                dtype=first_token.dtype,
                device=last_hidden.device,
            )
            return empty, []

        past_self_kvs: List[Optional[Tuple[Tensor, Tensor]]] = [None] * self.depth
        cur_token = first_token
        cur_hidden = last_hidden
        # Re-project MTP hidden back to D_main dim or reuse last_hidden across draft steps
        drafted: List[Tensor] = []
        step_logits: List[Tensor] = []

        for _ in range(draft_len):
            x = self._fuse_inputs(cur_hidden, cur_token)
            for idx, layer in enumerate(self.layers):
                x, past_self_kvs[idx] = layer(
                    x,
                    main_kv=main_last_kv,
                    past_self_kv=past_self_kvs[idx],
                    cross_attn_mask=None,  # Full access to prefix main KV cache
                )
            x_norm = self.final_norm(x)

            if self.use_clustered_head:
                cand_logits, cand_ids = self.clustered_head(x_norm, full_logits=False)
                if self.config.final_logit_softcap is not None:
                    cap = self.config.final_logit_softcap
                    cand_logits = torch.tanh(cand_logits / cap) * cap
                best_idx = cand_logits.argmax(dim=-1, keepdim=True)  # (B, 1, 1)
                next_tok = cand_ids.gather(-1, best_idx).squeeze(-1)  # (B, 1)
                step_logits.append(cand_logits)
            else:
                logits = self.lm_head(x_norm)
                if self.config.final_logit_softcap is not None:
                    cap = self.config.final_logit_softcap
                    logits = torch.tanh(logits / cap) * cap
                next_tok = logits.argmax(dim=-1)  # (B, 1)
                step_logits.append(logits)

            drafted.append(next_tok)
            cur_token = next_tok

        return torch.cat(drafted, dim=1), step_logits


# -----------------------------------------------------------------------------
# Optional Unified Encoder-Free Multimodality (Gemma 4 12B Unified Style)
# -----------------------------------------------------------------------------


class UnifiedMultimodalEmbedder(nn.Module):
    """
    Encoder-free multimodal embedder (Gemma 4 12B Unified):
      - Vision: splits raw RGB images into P x P patches (default 48x48), projects
        directly into `dim` via a single linear matmul, adds factorized 2D X/Y
        positional lookup embeddings, and applies RMSNorm.
      - Audio: slices raw 16 kHz waveforms into temporal frames (default 640 samples
        = 40ms), linearly projects directly into `dim`, and applies RMSNorm.
    """

    def __init__(self, config: NeonConfig):
        super().__init__()
        self.dim = config.dim
        self.patch_size = config.image_patch_size
        self.image_channels = config.image_channels
        self.max_grid_size = config.image_max_grid_size

        self.audio_frame_samples = config.audio_frame_samples
        self.audio_hop_samples = config.audio_hop_samples or config.audio_frame_samples

        # Vision: single linear projection + factorized 2D X/Y coordinate embeddings + RMSNorm
        patch_dim = self.image_channels * self.patch_size * self.patch_size
        self.image_proj = nn.Linear(patch_dim, config.dim, bias=False)
        self.image_pos_x = nn.Embedding(self.max_grid_size, config.dim)
        self.image_pos_y = nn.Embedding(self.max_grid_size, config.dim)
        self.image_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

        # Audio: single linear frame projection + RMSNorm (sequential; relies on decoder RoPE)
        self.audio_proj = nn.Linear(self.audio_frame_samples, config.dim, bias=False)
        self.audio_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    def embed_images(self, images: Tensor) -> Tensor:
        """
        Args:
            images: (B, C, H, W) raw image tensor
        Returns:
            patch_embeds: (B, num_patches, dim)
        """
        B, C, H, W = images.shape
        P = self.patch_size
        pad_h = (P - H % P) % P
        pad_w = (P - W % P) % P
        if pad_h > 0 or pad_w > 0:
            images = F.pad(images, (0, pad_w, 0, pad_h))

        H_p = images.shape[2] // P
        W_p = images.shape[3] // P
        if H_p > self.max_grid_size or W_p > self.max_grid_size:
            raise ValueError(
                f"Image patch grid ({H_p}x{W_p}) exceeds image_max_grid_size={self.max_grid_size}."
            )

        # Patchify: (B, C, H_p, P, W_p, P) -> (B, H_p * W_p, C * P * P)
        patches = (
            images.view(B, C, H_p, P, W_p, P)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(B, H_p * W_p, C * P * P)
        )
        x = self.image_proj(patches)

        # Add factorized 2D X/Y positional embeddings
        y_coords = torch.arange(H_p, device=images.device)
        x_coords = torch.arange(W_p, device=images.device)
        pos_2d = (
            self.image_pos_y(y_coords)[:, None, :]
            + self.image_pos_x(x_coords)[None, :, :]
        ).view(1, H_p * W_p, self.dim)

        return self.image_norm(x + pos_2d)

    def embed_audio(self, waveforms: Tensor) -> Tensor:
        """
        Args:
            waveforms: (B, L) or (B, 1, L) raw audio waveform tensor (e.g. 16 kHz)
        Returns:
            audio_embeds: (B, num_frames, dim)
        """
        if waveforms.ndim == 3:
            if waveforms.shape[1] != 1:
                raise ValueError(
                    f"Expected mono audio of shape (B, L) or (B, 1, L), got {tuple(waveforms.shape)}."
                )
            waveforms = waveforms.squeeze(1)
        B, L = waveforms.shape
        frame_len = self.audio_frame_samples
        hop = self.audio_hop_samples

        if L < frame_len:
            waveforms = F.pad(waveforms, (0, frame_len - L))
        else:
            rem = (L - frame_len) % hop
            if rem != 0:
                waveforms = F.pad(waveforms, (0, hop - rem))

        frames = waveforms.unfold(
            dimension=-1, size=frame_len, step=hop
        )  # (B, num_frames, frame_len)
        return self.audio_norm(self.audio_proj(frames))


# -----------------------------------------------------------------------------
# Full Open-Neon Model
# -----------------------------------------------------------------------------


@dataclass
class NeonOutput:
    logits: Tensor
    hidden_states: Tensor
    past_kvs: List[Tuple[Tensor, Tensor]]
    loss: Optional[Tensor] = None
    lm_loss: Optional[Tensor] = None
    aux_loss: Optional[Tensor] = None
    mtp_loss: Optional[Tensor] = None
    mtp_logits: Optional[Tensor] = None


class OpenNeon(nn.Module):
    """
    Open-Neon: Gemini 4 Neon-inspired Sparse MoE Transformer with:
      - Gemma 4 Hybrid Attention (5:1 local/global, p-RoPE, QK-Norm, K=V global sharing)
      - Attention Residuals (Block AttnRes / Full AttnRes)
      - Sparse Mixture-of-Experts (Routed + Shared GeGLU experts)
      - Gemma 4 Multi-Token Prediction (MTP) Drafter head
    """

    def __init__(self, config: NeonConfig):
        super().__init__()
        self.config = config
        self.embed_scale = math.sqrt(config.dim)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [NeonDecoderLayer(config, layer_idx=i) for i in range(config.depth)]
        )
        # Final depth-wise Attention Residual aggregation before output norm
        self.final_attn_res = AttentionResidual(config.dim, eps=config.rms_norm_eps)
        self.final_norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.multimodal_embedder: Optional[UnifiedMultimodalEmbedder] = (
            UnifiedMultimodalEmbedder(config) if config.use_multimodal else None
        )
        self.mtp_drafter: Optional[MTPDrafter] = (
            MTPDrafter(config) if config.use_mtp else None
        )

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_inputs_embeds(
        self,
        input_ids: Tensor,
        images: Optional[Tensor] = None,
        audio: Optional[Tensor] = None,
    ) -> Tuple[Tensor, int]:
        """
        Embed text tokens and optionally fuse raw image patches / audio waveforms.
        Returns:
            embeds: (B, T_total, dim)
            prefix_len: number of prepended multimodal tokens (0 if spliced in-place or text-only)
        """
        h = self.embed_tokens(input_ids) * self.embed_scale
        if images is None and audio is None:
            return h, 0

        if self.multimodal_embedder is None:
            raise RuntimeError(
                "Received `images` or `audio`, but `config.use_multimodal` is False."
            )

        prefix_chunks: List[Tensor] = []

        if images is not None:
            img_embeds = self.multimodal_embedder.embed_images(images).to(h.dtype)
            if (
                self.config.image_token_id is not None
                and (input_ids == self.config.image_token_id).any()
            ):
                mask = input_ids == self.config.image_token_id
                counts = mask.sum(dim=1)
                expected = img_embeds.shape[1]
                if not torch.all(counts == expected):
                    raise ValueError(
                        f"Each sequence must contain exactly {expected} image placeholder tokens, got {counts.tolist()}."
                    )
                h = h.clone()
                h[mask] = img_embeds.reshape(-1, self.config.dim)
            else:
                prefix_chunks.append(img_embeds)

        if audio is not None:
            aud_embeds = self.multimodal_embedder.embed_audio(audio).to(h.dtype)
            if (
                self.config.audio_token_id is not None
                and (input_ids == self.config.audio_token_id).any()
            ):
                mask = input_ids == self.config.audio_token_id
                counts = mask.sum(dim=1)
                expected = aud_embeds.shape[1]
                if not torch.all(counts == expected):
                    raise ValueError(
                        f"Each sequence must contain exactly {expected} audio placeholder tokens, got {counts.tolist()}."
                    )
                h = h.clone()
                h[mask] = aud_embeds.reshape(-1, self.config.dim)
            else:
                prefix_chunks.append(aud_embeds)

        if not prefix_chunks:
            return h, 0

        prefix = torch.cat(prefix_chunks, dim=1)
        return torch.cat([prefix, h], dim=1), prefix.shape[1]

    def forward(
        self,
        input_ids: Tensor,
        targets: Optional[Tensor] = None,
        past_kvs: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None,
        images: Optional[Tensor] = None,
        audio: Optional[Tensor] = None,
    ) -> NeonOutput:
        # 1. Unified token + optional encoder-free image/audio embeddings
        h0, prefix_len = self._build_inputs_embeds(
            input_ids, images=images, audio=audio
        )

        # If multimodal tokens were prepended, align targets with -100 ignore_index on the prefix
        if (
            targets is not None
            and prefix_len > 0
            and targets.shape[1] == input_ids.shape[1]
        ):
            ignore_prefix = torch.full(
                (targets.shape[0], prefix_len),
                -100,
                dtype=targets.dtype,
                device=targets.device,
            )
            targets = torch.cat([ignore_prefix, targets], dim=1)

        # 2. Initialize Block / Full Attention Residual state
        total_sublayers = self.config.depth * 2
        sublayers_per_block = max(
            1, math.ceil(total_sublayers / self.config.attn_res_num_blocks)
        )
        res_state = BlockAttnResState(
            initial_state=h0,
            mode=self.config.attn_res_mode,
            sublayers_per_block=sublayers_per_block,
        )

        # 3. Decoder layers
        present_kvs: List[Tuple[Tensor, Tensor]] = []
        total_aux_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)

        for i, layer in enumerate(self.layers):
            layer_past = past_kvs[i] if past_kvs is not None else None
            kv, aux_loss = layer(res_state, past_kv=layer_past)
            present_kvs.append(kv)
            total_aux_loss = total_aux_loss + aux_loss

        total_aux_loss = total_aux_loss / self.config.depth

        # 4. Final Attention Residual aggregation + RMSNorm + LM Head
        hidden_states = self.final_norm(self.final_attn_res(res_state.get_candidates()))
        logits = self.lm_head(hidden_states)
        if self.config.final_logit_softcap is not None:
            cap = self.config.final_logit_softcap
            logits = torch.tanh(logits / cap) * cap

        # 5. Optional losses (LM + MoE Load Balancing + MTP Drafter)
        loss = None
        lm_loss = None
        mtp_loss = None
        mtp_logits = None

        if targets is not None:
            if (targets != -100).any():
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            else:
                lm_loss = logits.sum() * 0.0
            loss = lm_loss + self.config.router_aux_loss_coef * total_aux_loss

            # Gemma 4 MTP training loss: predict token t+2 from (h_t, token_{t+1})
            if self.mtp_drafter is not None and h0.shape[1] > 1:
                mtp_hidden = hidden_states[:, :-1, :]
                valid_prev = targets[:, :-1] != -100
                mtp_next_toks = targets[:, :-1].masked_fill(~valid_prev, 0)
                # Do not supervise t+2 from masked/prefix positions where token_{t+1} is unknown
                mtp_targets = targets[:, 1:].masked_fill(~valid_prev, -100)
                # Slice main last-layer KV to matching prefix length past_len + T - 1
                last_k, last_v = present_kvs[-1]
                mtp_main_kv = (last_k[:, :, :-1, :], last_v[:, :, :-1, :])
                mtp_past_len = (
                    past_kvs[-1][0].shape[2]
                    if (past_kvs is not None and past_kvs[-1] is not None)
                    else 0
                )

                mtp_logits, cluster_scores = self.mtp_drafter(
                    main_hidden_states=mtp_hidden,
                    next_token_ids=mtp_next_toks,
                    main_last_kv=mtp_main_kv,
                    past_len=mtp_past_len,
                    valid_token_mask=valid_prev,
                    return_cluster_scores=True,
                )
                if (mtp_targets != -100).any():
                    mtp_loss = F.cross_entropy(
                        mtp_logits.reshape(-1, mtp_logits.size(-1)),
                        mtp_targets.reshape(-1),
                        ignore_index=-100,
                    )
                    if cluster_scores is not None:
                        cluster_size = self.mtp_drafter.clustered_head.cluster_size
                        cluster_targets = torch.where(
                            mtp_targets != -100,
                            mtp_targets // cluster_size,
                            torch.full_like(mtp_targets, -100),
                        )
                        mtp_loss = mtp_loss + F.cross_entropy(
                            cluster_scores.reshape(-1, cluster_scores.size(-1)),
                            cluster_targets.reshape(-1),
                            ignore_index=-100,
                        )
                else:
                    mtp_loss = mtp_logits.sum() * 0.0
                loss = loss + self.config.mtp_loss_weight * mtp_loss

        return NeonOutput(
            logits=logits,
            hidden_states=hidden_states,
            past_kvs=present_kvs,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=total_aux_loss,
            mtp_loss=mtp_loss,
            mtp_logits=mtp_logits,
        )

    @torch.no_grad()
    def speculative_draft(
        self,
        input_ids: Tensor,
        draft_len: int = 4,
        images: Optional[Tensor] = None,
        audio: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Run a main-model forward pass and immediately draft `draft_len` future
        tokens using the Gemma 4 MTP drafter head (no MTP prefill required).

        Returns:
            first_token:  (B, 1) greedy next token from the main model
            draft_tokens: (B, draft_len) tokens drafted by the MTP head
        """
        if self.mtp_drafter is None:
            raise RuntimeError("MTP drafter is disabled in NeonConfig (use_mtp=False).")

        out = self.forward(input_ids, images=images, audio=audio)
        first_token = out.logits[:, -1:, :].argmax(dim=-1)  # (B, 1)
        last_hidden = out.hidden_states[:, -1:, :]  # (B, 1, D)
        draft_tokens, _ = self.mtp_drafter.draft(
            last_hidden=last_hidden,
            first_token=first_token,
            main_last_kv=out.past_kvs[-1],
            draft_len=draft_len,
        )
        return first_token, draft_tokens
