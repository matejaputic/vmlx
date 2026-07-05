"""MiniMax-M3 JANG loader quantization contracts."""

import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn


def _tiny_m3_config():
    q = {
        "bits": 8,
        "group_size": 64,
    }
    for proj in ("gate_proj", "up_proj", "down_proj"):
        q[f"language_model.model.layers.3.block_sparse_moe.switch_mlp.{proj}"] = {
            "bits": 2,
            "group_size": 128,
            "mode": "affine",
        }
    return {
        "model_type": "minimax_m3_vl",
        "hidden_size": 256,
        "intermediate_size": 128,
        "num_local_experts": 4,
        "quantization": q,
    }


def _tiny_m3_model():
    from vmlx_engine.models.minimax_m3.m3_affine2_switch import (
        MiniMaxM3Affine2SwitchGLU,
    )

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.switch_mlp = MiniMaxM3Affine2SwitchGLU(
                256,
                128,
                4,
                bias=False,
            )

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _MLP()

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Layer() for _ in range(4)]

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

    return _Model()


def test_minimax_m3_switch_expert_rebuild_honors_forward_remapped_quantization(monkeypatch):
    monkeypatch.setenv("VMLX_M3_AFFINE2_SWITCH", "1")
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    from vmlx_engine.models.minimax_m3.m3_affine2_switch import (
        can_use_affine2_switchglu,
    )
    from vmlx_engine.utils.jang_loader import (
        _rebuild_minimax_m3_switch_experts,
        _upgrade_switch_to_quantized,
    )

    model = _tiny_m3_model()
    _upgrade_switch_to_quantized(model, bits=8, group_size=64)

    switch = model.model.layers[3].mlp.switch_mlp
    assert switch.gate_proj.bits == 8
    assert switch.gate_proj.group_size == 64

    rebuilt = _rebuild_minimax_m3_switch_experts(model, _tiny_m3_config())

    assert rebuilt == 3
    for proj_name, expected_in, expected_out in (
        ("gate_proj", 256, 128),
        ("up_proj", 256, 128),
        ("down_proj", 128, 256),
    ):
        proj = getattr(switch, proj_name)
        assert isinstance(proj, QuantizedSwitchLinear)
        assert proj.input_dims == expected_in
        assert proj.output_dims == expected_out
        assert proj.num_experts == 4
        assert proj.bits == 2
        assert proj.group_size == 128
        assert proj.mode == "affine"

    x = mx.zeros((1, 1, 256), dtype=mx.bfloat16)
    indices = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
    assert can_use_affine2_switchglu(switch, x, indices)


def test_minimax_m3_skips_generic_jang_norm_shift():
    from vmlx_engine.utils.jang_loader import apply_jang_norm_shift

    class _Norm(nn.Module):
        def __init__(self):
            super().__init__()
            # Mean < 0.5 intentionally trips the generic JANG norm-shift probe.
            self.weight = mx.zeros((4,))

    class _SelfAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_norm = _Norm()
            self.k_norm = _Norm()

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _Norm()
            self.post_attention_layernorm = _Norm()
            self.self_attn = _SelfAttn()

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Layer()]
            self.norm = _Norm()

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_type = "minimax_m3_vl"
            self.args = SimpleNamespace(model_type="minimax_m3_vl")
            self.model = _Inner()

    model = _Model()
    before = float(mx.mean(model.model.layers[0].input_layernorm.weight))

    patched = apply_jang_norm_shift(model)

    after = float(mx.mean(model.model.layers[0].input_layernorm.weight))
    assert patched == 0
    assert before == 0.0
    assert after == 0.0


def test_cli_minimax_m3_policy_for_hf_id_disables_generic_cache(monkeypatch):
    from vmlx_engine.cli import _apply_minimax_m3_runtime_policy

    messages = []

    class _Logger:
        def info(self, msg, *args):
            messages.append(msg % args if args else msg)

        def warning(self, msg, *args):
            messages.append(msg % args if args else msg)

    args = SimpleNamespace(
        is_mllm=True,
        enable_jit=True,
        use_paged_cache=True,
        kv_cache_quantization="q4",
        kv_cache_quantization_explicit=True,
        tool_call_parser="minimax_m3",
        reasoning_parser="minimax_m3",
    )
    monkeypatch.setenv("VMLX_FORCE_TQ_AUTO", "1")
    monkeypatch.delenv("VMLX_DISABLE_TQ_KV", raising=False)
    monkeypatch.delenv("VMLX_M3_VL", raising=False)

    applied = _apply_minimax_m3_runtime_policy(
        args,
        _Logger(),
        model_type="minimax_m3_vl",
        has_vl=True,
    )

    assert applied is True
    assert args.is_mllm is False
    assert args.enable_jit is False
    assert args.use_paged_cache is False
    assert args.kv_cache_quantization == "none"
    assert args.kv_cache_quantization_explicit is False
    assert args._m3_force_no_kv_cache_quantization is True
    assert args._minimax_m3_runtime_policy_applied is True
    assert os.environ["VMLX_M3_VL"] == "1"
    assert os.environ["VMLX_DISABLE_TQ_KV"] == "1"
    assert "VMLX_FORCE_TQ_AUTO" not in os.environ
    assert any("MiniMax-M3 AUTODETECTED" in msg for msg in messages)
    assert any("disabling generic --use-paged-cache" in msg for msg in messages)
