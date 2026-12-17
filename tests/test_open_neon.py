import pytest
import torch

from open_neon import NeonConfig, OpenNeon, SparseMoE


def _tiny_config(**overrides) -> NeonConfig:
    cfg = NeonConfig.small()
    cfg.vocab_size = 512
    cfg.dim = 64
    cfg.depth = 3
    cfg.global_layer_every = 3
    cfg.sliding_window_size = 8
    cfg.num_heads = 4
    cfg.num_kv_heads = 2
    cfg.head_dim = 16
    cfg.num_global_kv_heads = 2
    cfg.global_head_dim = 32
    cfg.num_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_dim = 32
    cfg.shared_intermediate_dim = 64
    cfg.attn_res_num_blocks = 2
    cfg.mtp_dim = 32
    cfg.mtp_depth = 2
    cfg.mtp_num_heads = 2
    cfg.mtp_num_kv_heads = 1
    cfg.mtp_head_dim = 16
    cfg.mtp_intermediate_dim = 64
    cfg.mtp_sliding_window_size = 8
    cfg.mtp_num_clusters = 16
    cfg.mtp_cluster_top_k = 4
    cfg.image_patch_size = 16
    cfg.image_max_grid_size = 8
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_causal_masking_no_future_leakage():
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = OpenNeon(cfg).eval()
    x1 = torch.randint(1, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 7) % (cfg.vocab_size - 1) + 1
    with torch.no_grad():
        o1 = model(x1)
        o2 = model(x2)
    assert torch.allclose(o1.logits[:, :8], o2.logits[:, :8], atol=1e-5)


@pytest.mark.parametrize("attn_res_mode", ["block", "full"])
def test_kv_cache_incremental_parity(attn_res_mode):
    torch.manual_seed(1)
    cfg = _tiny_config(attn_res_mode=attn_res_mode, sliding_window_size=6)
    model = OpenNeon(cfg).eval()
    x = torch.randint(1, cfg.vocab_size, (1, 14))
    with torch.no_grad():
        full = model(x).logits
        prefill = model(x[:, :10])
        step = model(x[:, 10:], past_kvs=prefill.past_kvs).logits
    assert torch.allclose(full[:, 10:], step, atol=1e-4)


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_sparse_moe_aux_loss_uniform_equals_one(top_k):
    cfg = _tiny_config(num_experts=8, num_experts_per_tok=top_k)
    moe = SparseMoE(cfg)
    with torch.no_grad():
        moe.router.weight.zero_()
    x = torch.randn(2, 12, cfg.dim)
    _, aux_loss = moe(x)
    assert aux_loss.item() == pytest.approx(1.0, abs=1e-4)


def test_clustered_vocab_head_trains_cluster_router():
    torch.manual_seed(2)
    cfg = _tiny_config(mtp_use_clustered_head=True)
    model = OpenNeon(cfg)
    x = torch.randint(1, cfg.vocab_size, (2, 12))
    y = torch.randint(1, cfg.vocab_size, (2, 12))

    out = model(x, targets=y)
    out.loss.backward()

    grad = model.mtp_drafter.clustered_head.cluster_proj.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0

    # Direct MTPDrafter.forward call keeps backward-compatible Tensor return
    with torch.no_grad():
        logits_only = model.mtp_drafter(
            out.hidden_states[:, :-1, :],
            y[:, :-1],
            (out.past_kvs[-1][0][:, :, :-1, :], out.past_kvs[-1][1][:, :, :-1, :]),
        )
    assert isinstance(logits_only, torch.Tensor)
    assert logits_only.shape == (2, 11, cfg.vocab_size)


def test_mtp_ignore_index_boundary_does_not_leak_token_zero():
    torch.manual_seed(3)
    cfg = _tiny_config(use_multimodal=True)
    model = OpenNeon(cfg).eval()
    # Vocab token 0 never appears in input_ids or targets
    x = torch.randint(1, cfg.vocab_size, (2, 12))
    y = torch.randint(1, cfg.vocab_size, (2, 12))
    y[:, :4] = -100  # prompt-masked boundary in addition to multimodal prefix
    images = torch.randn(2, 3, 32, 32)

    with torch.no_grad():
        loss_before = model(x, targets=y, images=images).mtp_loss.item()
        model.mtp_drafter.embed_tokens.weight[0] += 100.0
        loss_after = model(x, targets=y, images=images).mtp_loss.item()

    assert loss_before == pytest.approx(loss_after, abs=1e-6)


def test_all_masked_targets_stay_finite_and_backward():
    torch.manual_seed(4)
    cfg = _tiny_config()
    model = OpenNeon(cfg)
    x = torch.randint(1, cfg.vocab_size, (2, 10))

    # Only first position supervised -> mtp_targets is entirely -100
    y_partial = torch.full((2, 10), -100, dtype=torch.long)
    y_partial[:, 0] = 5
    out_partial = model(x, targets=y_partial)
    assert torch.isfinite(out_partial.loss)
    assert out_partial.mtp_loss.item() == 0.0
    out_partial.loss.backward()

    # Entirely masked targets -> both lm_loss and mtp_loss stay finite (0.0)
    model.zero_grad()
    y_empty = torch.full((2, 10), -100, dtype=torch.long)
    out_empty = model(x, targets=y_empty)
    assert torch.isfinite(out_empty.loss)
    assert out_empty.lm_loss.item() == 0.0
    assert out_empty.mtp_loss.item() == 0.0
    out_empty.loss.backward()


def test_mtp_cross_attention_uses_past_len_with_past_kvs():
    torch.manual_seed(5)
    cfg = _tiny_config()
    model = OpenNeon(cfg).eval()
    x = torch.randint(1, cfg.vocab_size, (1, 12))
    y = torch.randint(1, cfg.vocab_size, (1, 12))

    # Perturb token at index 5 (inside cached prefix [0..7], beyond index 0)
    x_alt = x.clone()
    x_alt[:, 5] = (x_alt[:, 5] + 11) % (cfg.vocab_size - 1) + 1

    with torch.no_grad():
        pref1 = model(x[:, :8])
        pref2 = model(x_alt[:, :8])
        # Use identical current chunk hidden states & tokens, differing ONLY in prefix KV slot 5
        h_chunk = model(x[:, 8:], past_kvs=pref1.past_kvs).hidden_states[:, :-1, :]
        kv1 = (pref1.past_kvs[-1][0], pref1.past_kvs[-1][1])
        # Append 3 dummy current KV steps to simulate past_len=8, T=3
        cur_k = torch.zeros(1, cfg.num_global_kv_heads, 3, cfg.global_head_dim)
        cur_v = torch.zeros_like(cur_k)
        full_kv1 = (torch.cat([kv1[0], cur_k], dim=2), torch.cat([kv1[1], cur_v], dim=2))
        full_kv2 = (
            torch.cat([pref2.past_kvs[-1][0], cur_k], dim=2),
            torch.cat([pref2.past_kvs[-1][1], cur_v], dim=2),
        )
        out1 = model.mtp_drafter(h_chunk, y[:, 8:-1], full_kv1, past_len=8)
        out2 = model.mtp_drafter(h_chunk, y[:, 8:-1], full_kv2, past_len=8)

    # Query 0 (at global position 8) MUST attend to cached prefix position 5
    assert (out1[:, 0] - out2[:, 0]).abs().max().item() > 1e-4


def test_speculative_draft_zero_and_negative_len():
    torch.manual_seed(6)
    cfg = _tiny_config(mtp_use_clustered_head=True)
    model = OpenNeon(cfg).eval()
    x = torch.randint(1, cfg.vocab_size, (2, 8))

    first, empty_drafts = model.speculative_draft(x, draft_len=0)
    assert first.shape == (2, 1)
    assert empty_drafts.shape == (2, 0)

    with pytest.raises(ValueError, match="non-negative"):
        model.speculative_draft(x, draft_len=-1)


def test_multimodal_placeholder_validation_and_mono_audio():
    torch.manual_seed(7)
    cfg = _tiny_config(use_multimodal=True, image_token_id=1, audio_token_id=2)
    model = OpenNeon(cfg).eval()

    # 32x32 image with patch 16 -> 4 patches per sequence; 6+2=8 would silently bleed across batch
    x_bad = torch.full((2, 12), 3, dtype=torch.long)
    x_bad[0, :6] = 1
    x_bad[1, :2] = 1
    imgs = torch.randn(2, 3, 32, 32)
    with pytest.raises(ValueError, match="image placeholder tokens"):
        model(x_bad, images=imgs)

    # Exact per-sample placeholder count succeeds
    x_ok = torch.full((2, 12), 3, dtype=torch.long)
    x_ok[:, :4] = 1
    out = model(x_ok, images=imgs)
    assert out.logits.shape == (2, 12, cfg.vocab_size)

    # Multi-channel 3D audio raises explicit ValueError instead of unpacking crash
    stereo = torch.randn(2, 2, 1280)
    with pytest.raises(ValueError, match="Expected mono audio"):
        model(torch.randint(3, cfg.vocab_size, (2, 8)), audio=stereo)


def test_bfloat16_autocast_forward_backward():
    torch.manual_seed(8)
    cfg = _tiny_config()
    model = OpenNeon(cfg)
    x = torch.randint(1, cfg.vocab_size, (2, 12))
    y = torch.randint(1, cfg.vocab_size, (2, 12))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, targets=y)
    assert torch.isfinite(out.loss)
    out.loss.backward()
