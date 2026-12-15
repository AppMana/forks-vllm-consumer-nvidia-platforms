# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import vllm.model_executor.layers.quantization.dsv4_int as dsv4_int_module
from tools.ampere.dsv4_checkpoint_audit import classify_tensor, matched_scale_name
from tools.ampere.dsv4_requant_checkpoint import convert_checkpoint
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.dsv4_int import (
    Dsv4Int4MoEMethod,
    Dsv4Int8LinearMethod,
    Dsv4IntConfig,
    Dsv4Mxfp4Int8Config,
    _e2m1_nibble_to_fp32,
    _e8m0_to_fp32_scale,
    _unpack_int4_pairs,
    dequantize_allspark_uint8_w8a16,
    dequantize_fp8_block_to_bf16,
    dequantize_humming_uint,
    dequantize_int4_w4a16,
    dequantize_int8_w8a16,
    dequantize_uint4_asym_w4a16,
    quantize_fp32_to_uint4_asym_w4a16,
    requantize_fp8_to_allspark_uint8_w8a16,
    requantize_fp8_to_humming_uint8_channel,
    requantize_fp8_to_int8_w8a16,
    requantize_mxfp4_to_humming_uint,
    requantize_mxfp4_to_int4_w4a16,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
    marlin_moe_permute_scales,
)
from vllm.model_executor.model_loader.weight_utils import get_quant_config
from vllm.models.deepseek_v4.nvidia.model import (
    _get_deepseek_v4_scale_fmt,
    _make_deepseek_v4_weights_mapper,
)
from vllm.scalar_type import scalar_types


def _snr_db(reference: torch.Tensor, actual: torch.Tensor) -> float:
    noise = (reference.float() - actual.float()).norm()
    return (20 * torch.log10(reference.float().norm() / noise)).item()


def _pack_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    low = nibbles[..., 0::2]
    high = nibbles[..., 1::2]
    return (((high & 0x0F) << 4) | (low & 0x0F)).view(torch.int8)


def test_dsv4_int_quantization_config_registered():
    assert get_quantization_config("dsv4_int") is Dsv4IntConfig
    assert get_quantization_config("dsv4_mxfp4_int8") is Dsv4Mxfp4Int8Config
    cfg = Dsv4IntConfig.from_config({"quant_method": "dsv4_int"})
    assert cfg.get_name() == "dsv4_int"
    assert cfg.weight_block_size == (128, 128)

    channel_cfg = Dsv4IntConfig.from_config(
        {
            "quant_method": "dsv4_int",
            "config_groups": {
                "linears_w8a16": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "channel",
                    }
                }
            },
        }
    )
    assert channel_cfg.int8_weight_strategy == "channel"
    assert channel_cfg.weight_block_size is None

    hybrid_cfg = Dsv4Mxfp4Int8Config.from_config(
        {
            "quant_method": "dsv4_mxfp4_int8",
            "config_groups": {
                "linears_w8a16": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "channel",
                    }
                }
            },
        }
    )
    assert hybrid_cfg.get_name() == "dsv4_mxfp4_int8"
    assert hybrid_cfg.int8_weight_strategy == "channel"


def test_dsv4_int_top_level_vllm_block_enables_runtime():
    """get_quant_config copies the top-level "vllm" block alongside the
    quantization_config, so the block enables the dense W4A8 runtime."""
    quantization_config = {
        "quant_method": "dsv4_int",
        "config_groups": {
            "experts_w4a16": {
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                }
            },
            "linears_w8a16": {
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "channel",
                }
            },
        },
    }
    hf_config = SimpleNamespace(
        quantization_config=quantization_config,
        vllm={"kernels": [dsv4_int_module.DENSE_EXPERTS_INT8_ACTIVATION]},
    )
    model_config = SimpleNamespace(
        quantization="dsv4_int",
        hf_config=hf_config,
        hf_overrides={},
        quantization_config=None,
    )

    cfg = get_quant_config(model_config, SimpleNamespace())

    assert cfg.experimental_int8_runtime


def test_deepseek_v4_nvidia_scale_fmt_defaults_for_dsv4_int():
    class Config:
        quantization_config = {"quant_method": "dsv4_int"}

    assert _get_deepseek_v4_scale_fmt(Config()) == "ue8m0"


def test_deepseek_v4_nvidia_scale_fmt_preserves_explicit_value():
    class Config:
        quantization_config = {
            "quant_method": "deepseek_v4_fp8",
            "scale_fmt": "float32",
        }

    assert _get_deepseek_v4_scale_fmt(Config()) == "float32"


def test_dsv4_quant_configs_use_int8_for_remapped_mtp_projections():
    class FakeLinear(LinearBase):
        pass

    layer = FakeLinear.__new__(FakeLinear)
    prefixes = [
        "model.layers.61.e_proj",
        "model.layers.61.h_proj",
        "model.layers.62.e_proj",
        "model.layers.62.h_proj",
    ]
    for config_cls in (Dsv4IntConfig, Dsv4Mxfp4Int8Config):
        cfg = config_cls.from_config({"quant_method": config_cls.QUANT_METHOD_NAME})
        for prefix in prefixes:
            assert isinstance(cfg.get_quant_method(layer, prefix), Dsv4Int8LinearMethod)


def test_mxfp4_to_int4_requant_roundtrip():
    torch.manual_seed(0)
    rows = 16
    cols = 256
    nibbles = torch.randint(0, 16, (rows, cols), dtype=torch.uint8)
    packed = _pack_nibbles(nibbles)
    scale_bytes = torch.randint(120, 134, (rows, cols // 32), dtype=torch.uint8)

    result = requantize_mxfp4_to_int4_w4a16(packed, scale_bytes)
    int4_dequant = dequantize_int4_w4a16(
        result["qweight_packed"], result["scales"], group_size=32
    )

    fp4 = _e2m1_nibble_to_fp32(_unpack_int4_pairs(packed))
    scale = _e8m0_to_fp32_scale(scale_bytes)
    fp4_truth = (fp4.reshape(rows, -1, 32) * scale.unsqueeze(-1)).reshape(rows, cols)

    assert _snr_db(fp4_truth, int4_dequant) > 17.0


def test_mxfp4_to_int4_accepts_absmax8_scale_mode():
    nibbles = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7] * 4],
        dtype=torch.uint8,
    )
    packed = _pack_nibbles(nibbles)
    scale_bytes = torch.full((1, 1), 127, dtype=torch.uint8)

    absmax7 = requantize_mxfp4_to_int4_w4a16(
        packed,
        scale_bytes,
        scale_mode="absmax7",
    )
    absmax8 = requantize_mxfp4_to_int4_w4a16(
        packed,
        scale_bytes,
        scale_mode="absmax8",
    )

    fp4_truth = _e2m1_nibble_to_fp32(nibbles)
    dequant7 = dequantize_int4_w4a16(
        absmax7["qweight_packed"],
        absmax7["scales"],
        group_size=32,
    )
    dequant8 = dequantize_int4_w4a16(
        absmax8["qweight_packed"],
        absmax8["scales"],
        group_size=32,
    )

    assert torch.isfinite(fp4_truth).all()
    assert torch.isfinite(dequant7).all()
    assert torch.isfinite(dequant8).all()
    assert torch.allclose(absmax8["scales"], absmax7["scales"] * 7.0 / 8.0)


def test_mxfp4_to_int4_mse_scale_mode_beats_absmax7():
    torch.manual_seed(0)
    rows = 64
    cols = 1024
    nibbles = torch.randint(0, 16, (rows, cols), dtype=torch.uint8)
    packed = _pack_nibbles(nibbles)
    scale_bytes = torch.randint(120, 134, (rows, cols // 32), dtype=torch.uint8)

    fp4 = _e2m1_nibble_to_fp32(_unpack_int4_pairs(packed))
    scale = _e8m0_to_fp32_scale(scale_bytes)
    fp4_truth = (fp4.reshape(rows, -1, 32) * scale.unsqueeze(-1)).reshape(rows, cols)

    snrs = {}
    for mode in ("absmax7", "mse"):
        result = requantize_mxfp4_to_int4_w4a16(packed, scale_bytes, scale_mode=mode)
        dequant = dequantize_int4_w4a16(
            result["qweight_packed"], result["scales"], group_size=32
        )
        snrs[mode] = _snr_db(fp4_truth, dequant)

    # Real V4-Flash shards gain +5.5 to +6.1 dB; uniform-random synthetic
    # nibbles exercise the search less (~+1.7 dB), so the regression floor
    # here is +1.0 dB.
    assert snrs["mse"] > snrs["absmax7"] + 1.0, snrs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bits,group_size", [(3, 32), (4, 32), (3, 64), (3, 128)])
def test_mxfp4_to_humming_uint_roundtrips_through_humming(bits, group_size):
    """Codes packed for Humming unpack, through Humming's own dequantizer, to
    exactly the tool's reference dequant, and beat absmax scaling."""
    humming_weight = pytest.importorskip("humming.utils.weight")
    from humming import dtypes

    torch.manual_seed(0)
    rows, cols = 64, 1024
    nibbles = torch.randint(0, 16, (rows, cols), dtype=torch.uint8)
    packed = _pack_nibbles(nibbles)
    scale_bytes = torch.randint(120, 134, (rows, cols // 32), dtype=torch.uint8)
    fp4 = _e2m1_nibble_to_fp32(_unpack_int4_pairs(packed))
    scale = _e8m0_to_fp32_scale(scale_bytes)
    truth = (fp4.reshape(rows, -1, 32) * scale.unsqueeze(-1)).reshape(rows, cols)

    result = requantize_mxfp4_to_humming_uint(
        packed, scale_bytes, bits=bits, group_size=group_size
    )
    assert result["weight"].dtype == torch.int32
    assert result["weight"].shape == (rows, cols * bits // 32)
    assert result["weight_scale"].shape == (rows, cols // group_size)

    humming_dequant = humming_weight.dequantize_weight(
        result["weight"],
        weight_scale=result["weight_scale"].cuda(),
        zero_point=None,
        weight_scale_2=None,
        dtype=dtypes.DataType.from_str(f"uint{bits}"),
        packed=True,
    ).cpu()
    reference = dequantize_humming_uint(
        result["codes"], result["weight_scale"], bits=bits, group_size=group_size
    )
    torch.testing.assert_close(humming_dequant, reference, rtol=0, atol=0)

    absmax = requantize_mxfp4_to_humming_uint(
        packed, scale_bytes, bits=bits, group_size=group_size, scale_mode="absmax"
    )
    absmax_dequant = dequantize_humming_uint(
        absmax["codes"], absmax["weight_scale"], bits=bits, group_size=group_size
    )
    assert _snr_db(truth, reference) > _snr_db(truth, absmax_dequant) + 0.5


def test_mxfp4_to_humming_uint4_matches_int4_w4a16_codes():
    """At 4 bits the Humming path picks the same MSE scales and codes as the
    existing W4A16 path (bias 8), so the two formats agree on the values."""
    torch.manual_seed(1)
    rows, cols = 16, 256
    nibbles = torch.randint(0, 16, (rows, cols), dtype=torch.uint8)
    packed = _pack_nibbles(nibbles)
    scale_bytes = torch.randint(120, 134, (rows, cols // 32), dtype=torch.uint8)

    humming = requantize_mxfp4_to_humming_uint(packed, scale_bytes, bits=4)
    w4a16 = requantize_mxfp4_to_int4_w4a16(packed, scale_bytes, scale_mode="mse")
    torch.testing.assert_close(humming["weight_scale"], w4a16["scales"])
    assert torch.equal(humming["codes"], _unpack_int4_pairs(w4a16["qweight_packed"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp8_block32_to_humming_uint8_channel_roundtrips_through_humming():
    """V4.1 FP8 linears (32x32 E8M0 blocks) become Humming uint8 per-channel
    weights whose codes are the AllSpark UINT8 codes (both bias 128)."""
    humming_weight = pytest.importorskip("humming.utils.weight")
    from humming import dtypes

    torch.manual_seed(0)
    n, k = 256, 512
    weight = (torch.randn(n, k) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 130, (n // 32, k // 32), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )

    result = requantize_fp8_to_humming_uint8_channel(weight, scale, block_size=(32, 32))
    assert result["weight"].dtype == torch.int32
    assert result["weight"].shape == (n, k // 4)
    assert result["weight_scale"].shape == (n, 1)

    allspark = requantize_fp8_to_allspark_uint8_w8a16(
        weight, scale, block_size=(32, 32)
    )
    humming_dequant = humming_weight.dequantize_weight(
        result["weight"],
        weight_scale=result["weight_scale"].cuda(),
        zero_point=None,
        weight_scale_2=None,
        dtype=dtypes.uint8,
        packed=True,
    ).cpu()
    expected = (allspark["qweight"].to(torch.float32) - 128.0) * allspark["scales"].to(
        torch.float32
    ).reshape(-1, 1)
    torch.testing.assert_close(humming_dequant, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_fp8_to_int8_requant_accepts_classic_fp32_block_scale():
    """A block scale may be stored as the MX-style UE8M0 byte or as a classic
    FP32 tile value. Both must dequantize to the same physical value and both
    must be accepted by the same requant helper."""
    torch.manual_seed(5)
    n = 256
    k = 256
    source = (torch.randn(n, k) * 0.5).clamp(-4, 4)
    weight_fp8 = source.to(torch.float8_e4m3fn)

    scale_bytes = torch.randint(123, 131, (2, 2), dtype=torch.uint8)
    scale_e8m0 = scale_bytes.view(torch.float8_e8m0fnu)
    scale_fp32 = _e8m0_to_fp32_scale(scale_e8m0)  # same physical scale, classic dtype

    e8m0_result = requantize_fp8_to_int8_w8a16(weight_fp8, scale_e8m0)
    fp32_result = requantize_fp8_to_allspark_uint8_w8a16(weight_fp8, scale_fp32)
    # Independently exercise dequantize_fp8_block_to_bf16 with the fp32 scale
    # too (used for the wo_a passthrough path).
    bf16_direct = dequantize_fp8_block_to_bf16(weight_fp8, scale_fp32)

    e8m0_dequant = dequantize_int8_w8a16(
        e8m0_result["qweight"], e8m0_result["scales"], block_size=(128, 128)
    )
    reference = (
        weight_fp8.to(torch.float32)
        * scale_fp32.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    )

    assert _snr_db(reference, e8m0_dequant) > 30.0
    assert _snr_db(reference, bf16_direct.float()) > 45.0
    assert fp32_result["qweight"].dtype is torch.uint8


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_fp8_to_int8_requant_roundtrip():
    torch.manual_seed(1)
    n = 256
    k = 256
    source = (torch.randn(n, k) * 0.5).clamp(-4, 4)
    weight_fp8 = source.to(torch.float8_e4m3fn)
    scale_bytes = torch.randint(123, 131, (2, 2), dtype=torch.uint8)
    scale_e8m0 = scale_bytes.view(torch.float8_e8m0fnu)

    result = requantize_fp8_to_int8_w8a16(weight_fp8, scale_e8m0)
    int8_dequant = dequantize_int8_w8a16(
        result["qweight"], result["scales"], block_size=(128, 128)
    )

    scale = _e8m0_to_fp32_scale(scale_e8m0)
    scale_full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    fp8_truth = weight_fp8.to(torch.float32) * scale_full[:n, :k]

    assert _snr_db(fp8_truth, int8_dequant) > 30.0


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_fp8_to_allspark_uint8_channel_requant_roundtrip():
    torch.manual_seed(11)
    n = 256
    k = 256
    source = (torch.randn(n, k) * 0.5).clamp(-4, 4)
    weight_fp8 = source.to(torch.float8_e4m3fn)
    scale_e8m0 = torch.randint(123, 131, (2, 2), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )

    result = requantize_fp8_to_allspark_uint8_w8a16(weight_fp8, scale_e8m0)
    int8_dequant = dequantize_allspark_uint8_w8a16(result["qweight"], result["scales"])

    scale = _e8m0_to_fp32_scale(scale_e8m0)
    scale_full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    fp8_truth = weight_fp8.to(torch.float32) * scale_full[:n, :k]

    assert result["qweight"].dtype is torch.uint8
    assert result["scales"].shape == (n,)
    assert _snr_db(fp8_truth, int8_dequant) > 30.0


def test_asymmetric_uint4_improves_biased_groups():
    x = torch.linspace(-0.1, 1.0, 256, dtype=torch.float32).reshape(8, 32)

    asym = quantize_fp32_to_uint4_asym_w4a16(x, group_size=32)
    asym_dequant = dequantize_uint4_asym_w4a16(
        asym["qweight_packed"],
        asym["scales"],
        asym["zero_points"],
        group_size=32,
    )

    scale = (
        x.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
        / 7.0
    )
    sym_dequant = torch.round(x / scale).clamp(-8, 7) * scale

    asym_rmse = torch.sqrt(torch.mean((x - asym_dequant.float()) ** 2))
    sym_rmse = torch.sqrt(torch.mean((x - sym_dequant) ** 2))
    assert asym_rmse < sym_rmse


def test_deepseek_v4_int4_mapper_keeps_expert_scale_suffix():
    mapper = _make_deepseek_v4_weights_mapper("int4")
    names = mapper.apply_list(
        [
            "layers.0.ffn.experts.0.w1.scale",
            "layers.0.attn.wq_a.scale",
        ]
    )

    assert names == [
        "model.layers.0.ffn.experts.0.w1.weight_scale",
        "model.layers.0.attn.wq_a.weight_scale_inv",
    ]


def test_dsv4_allspark_sm12x_default_and_diagnostic_switch(monkeypatch):
    monkeypatch.delenv("VLLM_DSV4_ALLSPARK_SM12X", raising=False)
    assert dsv4_int_module._dsv4_allspark_supported_device_capability(121)
    monkeypatch.setenv("VLLM_DSV4_ALLSPARK_SM12X", "1")
    assert dsv4_int_module._dsv4_allspark_supported_device_capability(121)
    monkeypatch.setenv("VLLM_DSV4_ALLSPARK_SM12X", "0")
    assert not dsv4_int_module._dsv4_allspark_supported_device_capability(121)
    # The diagnostic switch is scoped to SM12x and must not alter Ampere.
    assert dsv4_int_module._dsv4_allspark_supported_device_capability(86)


def test_dsv4_allspark_sm12x_cublas_threshold(monkeypatch):
    monkeypatch.delenv("VLLM_DSV4_ALLSPARK_SM12X_CUBLAS_M_THRESHOLD", raising=False)
    assert (
        dsv4_int_module._dsv4_allspark_cublas_m_threshold(121)
        == dsv4_int_module.ALLSPARK_AMPERE_M_CUBLAS_THRESHOLD
    )
    monkeypatch.setenv("VLLM_DSV4_ALLSPARK_SM12X_CUBLAS_M_THRESHOLD", "1048576")
    assert dsv4_int_module._dsv4_allspark_cublas_m_threshold(121) == 1048576
    assert (
        dsv4_int_module._dsv4_allspark_cublas_m_threshold(86)
        == dsv4_int_module.ALLSPARK_AMPERE_M_CUBLAS_THRESHOLD
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dsv4_channel_int8_linear_method_prefers_allspark_on_supported_device(
    monkeypatch,
):
    props = torch.cuda.get_device_properties()
    sm_version = props.major * 10 + props.minor
    if not (80 <= sm_version <= 89 or sm_version in (120, 121)):
        pytest.skip("AllSpark W8A16 channel path is unsupported on this GPU")
    if sm_version in (120, 121):
        monkeypatch.setenv("VLLM_DSV4_ALLSPARK_SM12X", "1")

    torch.manual_seed(14)
    m = 12
    n = 256
    k = 256
    dtype = torch.bfloat16
    device = torch.device("cuda")
    weight = torch.randn(n, k, device=device, dtype=torch.float32) * 0.02
    scale = weight.abs().amax(dim=1).clamp(min=torch.finfo(torch.float32).tiny) / 127.0
    q_signed = torch.round(weight / scale.unsqueeze(1)).clamp(-128, 127)
    q_biased = (q_signed.to(torch.int16) + 128).to(torch.uint8)

    class FakeLayer(torch.nn.Module):
        pass

    layer = FakeLayer()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(q_biased.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(
        scale.to(dtype).clone(), requires_grad=False
    )

    cfg = Dsv4IntConfig.from_config(
        {
            "quant_method": "dsv4_int",
            "config_groups": {
                "linears_w8a16": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "channel",
                    }
                }
            },
        }
    )
    method = Dsv4Int8LinearMethod(cfg, "model.layers.0.e_proj")
    method.process_weights_after_loading(layer)
    allspark_available = hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "allspark_w8a16_gemm"
    )
    if allspark_available:
        # AllSpark is the compact channel-W8A16 kernel (the Triton channel
        # path was removed: identical alignment gate, 2-5x slower). When the op
        # is present and dims are aligned, AllSpark takes the layer.
        assert layer._dsv4_int_allspark
    else:
        # Without the AllSpark op the layer falls through to the bf16 dequant.
        assert layer._dsv4_int_dequanted

    x = torch.randn(m, k, device=device, dtype=dtype) * 0.02
    actual = method.apply(layer, x)
    ref_weight = dequantize_allspark_uint8_w8a16(q_biased, scale.to(dtype)).to(dtype)
    reference = F.linear(x, ref_weight)
    torch.accelerator.synchronize()

    assert _snr_db(reference, actual) > 40.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_allspark_channel_int8_linear_method_matches_dequant_reference(monkeypatch):
    if not hasattr(torch.ops, "_C") or not hasattr(torch.ops._C, "allspark_w8a16_gemm"):
        pytest.skip("AllSpark W8A16 op is not available")
    props = torch.cuda.get_device_properties()
    sm_version = props.major * 10 + props.minor
    if not (80 <= sm_version <= 89 or sm_version in (120, 121)):
        pytest.skip("AllSpark W8A16 path is unsupported on this GPU")
    if sm_version in (120, 121):
        monkeypatch.setenv("VLLM_DSV4_ALLSPARK_SM12X", "1")

    torch.manual_seed(12)
    m = 12
    n = 1024
    k = 1024
    dtype = torch.bfloat16
    device = torch.device("cuda")
    weight = torch.randn(n, k, device=device, dtype=torch.float32) * 0.02
    scale = weight.abs().amax(dim=1).clamp(min=torch.finfo(torch.float32).tiny) / 127.0
    q_signed = torch.round(weight / scale.unsqueeze(1)).clamp(-128, 127)
    q_biased = (q_signed.to(torch.int16) + 128).to(torch.uint8)

    class FakeLayer(torch.nn.Module):
        pass

    layer = FakeLayer()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(q_biased.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(
        scale.to(dtype).clone(), requires_grad=False
    )

    cfg = Dsv4IntConfig.from_config(
        {
            "quant_method": "dsv4_int",
            "config_groups": {
                "linears_w8a16": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "channel",
                    }
                }
            },
        }
    )
    method = Dsv4Int8LinearMethod(cfg, "model.layers.0.attn.wq_a")
    assert method._try_process_allspark(layer)

    x = torch.randn(m, k, device=device, dtype=dtype) * 0.02
    actual = method.apply(layer, x)
    ref_weight = dequantize_allspark_uint8_w8a16(q_biased, scale.to(dtype)).to(dtype)
    reference = torch.nn.functional.linear(x, ref_weight)
    torch.accelerator.synchronize()

    assert _snr_db(reference, actual) > 45.0


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return (a @ b / (a.norm() * b.norm())).item()


def _make_wo_a_method(strategy: str) -> Dsv4Int8LinearMethod:
    cfg = Dsv4IntConfig.from_config(
        {
            "quant_method": "dsv4_int",
            "config_groups": {
                "linears_w8a16": {
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": strategy,
                    }
                }
            },
        }
    )
    method = Dsv4Int8LinearMethod(cfg, "model.layers.0.attn.wo_a")
    assert method.force_dequant
    return method


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_dequantize_fp8_block_to_bf16_matches_reference():
    torch.manual_seed(7)
    n = 256
    k = 256
    source = (torch.randn(n, k) * 0.5).clamp(-4, 4)
    weight_fp8 = source.to(torch.float8_e4m3fn)
    scale_e8m0 = torch.randint(120, 134, (2, 2), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )

    actual = dequantize_fp8_block_to_bf16(weight_fp8, scale_e8m0)

    scale = _e8m0_to_fp32_scale(scale_e8m0)
    scale_full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    reference = weight_fp8.to(torch.float32) * scale_full[:n, :k]

    assert actual.dtype is torch.bfloat16
    # e4m3 has 3 mantissa bits, bf16 has 7, so fp8 -> bf16 is essentially exact.
    assert torch.allclose(actual.float(), reference.to(torch.bfloat16).float())
    assert _snr_db(reference, actual) > 45.0


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_wo_a_bf16_direct_beats_int8_channel_accuracy(capsys):
    torch.manual_seed(21)
    n = 512
    k = 512
    source = (torch.randn(n, k) * 0.5).clamp(-4, 4)
    weight_fp8 = source.to(torch.float8_e4m3fn)
    scale_e8m0 = torch.randint(120, 134, (4, 4), dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )

    scale = _e8m0_to_fp32_scale(scale_e8m0)
    scale_full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    fp32_ref = weight_fp8.to(torch.float32) * scale_full[:n, :k]

    # (a) new path: fp8 -> bf16 direct
    a = dequantize_fp8_block_to_bf16(weight_fp8, scale_e8m0).float()
    # (b) today's path: fp8 -> int8 channelwise -> bf16
    channel = requantize_fp8_to_allspark_uint8_w8a16(weight_fp8, scale_e8m0)
    b = dequantize_allspark_uint8_w8a16(channel["qweight"], channel["scales"]).float()

    snr_a = _snr_db(fp32_ref, a)
    snr_b = _snr_db(fp32_ref, b)
    cos_a = _cosine(fp32_ref, a)
    cos_b = _cosine(fp32_ref, b)
    with capsys.disabled():
        print(
            f"\nwo_a accuracy vs fp32 fp8-dequant reference:\n"
            f"  (a) fp8->bf16 direct   : SNR={snr_a:6.2f} dB  cos={cos_a:.6f}\n"
            f"  (b) fp8->int8ch->bf16  : SNR={snr_b:6.2f} dB  cos={cos_b:.6f}\n"
            f"  gain (a-b)             : {snr_a - snr_b:6.2f} dB  "
            f"cos +{cos_a - cos_b:.6f}"
        )

    assert snr_a > snr_b
    assert cos_a > cos_b


@pytest.fixture
def single_rank_parallel_state():
    import tempfile

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(VllmConfig()):
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo",
        )
        initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )
        yield


@pytest.mark.parametrize("strategy", ["block", "channel"])
def test_wo_a_create_weights_registers_bf16_weight_and_nan_scale(
    strategy, single_rank_parallel_state
):
    method = _make_wo_a_method(strategy)

    class FakeLayer(torch.nn.Module):
        pass

    layer = FakeLayer()
    method.create_weights(
        layer,
        input_size_per_partition=256,
        output_partition_sizes=[128],
        input_size=256,
        output_size=128,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **k: None,
    )
    assert layer.weight.dtype is torch.bfloat16
    assert layer.weight.shape == (128, 256)
    # Sentinel: a native BF16 checkpoint never loads the scale.
    assert torch.isnan(layer.weight_scale_inv.data).all()
    assert layer.weight_scale_inv.is_checkpoint_optional


@pytest.mark.parametrize("strategy", ["block", "channel"])
def test_wo_a_native_bf16_load_skips_int8_dequant(strategy, monkeypatch):
    method = _make_wo_a_method(strategy)

    def _boom(*args, **kwargs):
        raise AssertionError("native BF16 wo_a must not go through INT8 dequant")

    monkeypatch.setattr(dsv4_int_module, "dequantize_allspark_uint8_w8a16", _boom)
    monkeypatch.setattr(dsv4_int_module, "dequantize_int8_w8a16", _boom)

    torch.manual_seed(3)
    n, k = 128, 256
    ref_weight = (torch.randn(n, k) * 0.02).to(torch.bfloat16)

    class FakeLayer(torch.nn.Module):
        pass

    layer = FakeLayer()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(ref_weight.clone(), requires_grad=False)
    # NaN sentinel scale => no scale carried by the checkpoint (native BF16).
    scale_shape = (1, 2) if strategy == "block" else (n,)
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.full(scale_shape, float("nan"), dtype=torch.bfloat16),
        requires_grad=False,
    )

    method.process_weights_after_loading(layer)

    assert getattr(layer, "_dsv4_int_dequanted", False)
    assert not getattr(layer, "_dsv4_int_allspark", False)
    assert layer.weight.dtype is torch.bfloat16
    assert torch.equal(layer.weight.data, ref_weight)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_wo_a_legacy_int8_block_scale_still_dequantizes():
    method = _make_wo_a_method("block")

    torch.manual_seed(4)
    n, k = 128, 256
    int8_codes = torch.randint(-128, 128, (n, k), dtype=torch.int8)
    scale = (torch.rand(1, 2, dtype=torch.float32) * 0.01 + 0.001).to(torch.bfloat16)

    # create_weights registers the wo_a weight as BF16; a legacy INT8 checkpoint
    # copies its integer codes losslessly into that BF16 param.
    class FakeLayer(torch.nn.Module):
        pass

    layer = FakeLayer()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(
        int8_codes.to(torch.bfloat16), requires_grad=False
    )
    layer.weight_scale_inv = torch.nn.Parameter(scale.clone(), requires_grad=False)

    method.process_weights_after_loading(layer)

    assert getattr(layer, "_dsv4_int_dequanted", False)
    reference = dequantize_int8_w8a16(int8_codes, scale, block_size=(128, 128))
    assert layer.weight.dtype is torch.bfloat16
    assert torch.equal(layer.weight.data, reference)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_requant_checkpoint_emits_bf16_wo_a_without_scale(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    wo_a_fp8 = torch.randn(128, 128).clamp(-2, 2).to(torch.float8_e4m3fn)
    wo_a_scale = torch.full((1, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    wq_a_fp8 = torch.randn(128, 128).clamp(-2, 2).to(torch.float8_e4m3fn)
    expert_packed = _pack_nibbles(torch.randint(0, 16, (4, 64), dtype=torch.uint8))
    preserved_final_tensors = {
        "hc_head_base": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "hc_head_fn": torch.arange(32, dtype=torch.float32).reshape(4, 8),
        "hc_head_scale": torch.tensor([0.25]),
        "head.weight": torch.arange(64, dtype=torch.bfloat16).reshape(8, 8),
        "norm.weight": torch.arange(8, dtype=torch.bfloat16),
    }
    tensors = {
        "layers.0.attn.wo_a.weight": wo_a_fp8,
        "layers.0.attn.wo_a.scale": wo_a_scale,
        "layers.0.attn.wq_a.weight": wq_a_fp8,
        "layers.0.attn.wq_a.scale": torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        "layers.0.ffn.experts.0.w1.weight": expert_packed,
        "layers.0.ffn.experts.0.w1.scale": torch.full((4, 2), 127, dtype=torch.uint8),
        **preserved_final_tensors,
    }
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 1,
                "expert_dtype": "fp4",
            }
        )
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap=None,
    )

    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert "layers.0.attn.wo_a.weight" in index["weight_map"]
    # No scale companion for wo_a.
    assert "layers.0.attn.wo_a.scale" not in index["weight_map"]
    assert "layers.0.attn.wo_a.weight_scale_inv" not in index["weight_map"]
    # wq_a still carries its INT8 scale.
    assert "layers.0.attn.wq_a.scale" in index["weight_map"]

    scale = _e8m0_to_fp32_scale(wo_a_scale)
    reference = (wo_a_fp8.to(torch.float32) * scale).to(torch.bfloat16)
    with safe_open(dst / shard_name, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        assert "layers.0.attn.wo_a.scale" not in keys
        wo_a = handle.get_tensor("layers.0.attn.wo_a.weight")
        assert wo_a.dtype is torch.bfloat16
        assert torch.equal(wo_a, reference)
        assert handle.get_tensor("layers.0.attn.wq_a.weight").dtype is torch.int8
        for name, source_tensor in preserved_final_tensors.items():
            assert torch.equal(handle.get_tensor(name), source_tensor)


def test_checkpoint_audit_classifies_deepseek_v4_precision_roles():
    assert classify_tensor("layers.2.ffn.experts.0.w1.weight", "I8") == (
        "routed_expert_mxfp4_weight",
        "quantize_asym_int4_awq_candidate",
    )
    assert classify_tensor("layers.2.attn.indexer.wq_b.weight", "F8_E4M3") == (
        "indexer_qk_fp8_weight",
        "measure_recall_then_quantize",
    )
    assert classify_tensor("layers.2.attn.compressor.wkv.weight", "BF16") == (
        "preserved_precision_tensor",
        "preserve",
    )
    assert classify_tensor("mtp.0.h_proj.scale", "F8_E8M0") == (
        "mtp_fp8_scale",
        "quantize_int8_w8a16_candidate",
    )
    # DSpark's restructured mtp.0 output projection (replaces e_proj/h_proj);
    # found missing via a full-checkpoint audit against the real DSpark data.
    assert classify_tensor("mtp.0.main_proj.weight", "F8_E4M3") == (
        "mtp_fp8_weight",
        "quantize_int8_w8a16_candidate",
    )
    assert classify_tensor("mtp.0.main_proj.scale", "F8_E8M0") == (
        "mtp_fp8_scale",
        "quantize_int8_w8a16_candidate",
    )
    assert classify_tensor("mtp.1.e_proj.weight", "F8_E4M3") == (
        "mtp_fp8_weight",
        "quantize_int8_w8a16_candidate",
    )
    assert matched_scale_name("layers.0.attn.wq_a.weight") == "layers.0.attn.wq_a.scale"
    assert classify_tensor("layers.2.ffn.experts.0.w1.scale", "F8_E8M0") == (
        "routed_expert_mxfp4_scale",
        "quantize_asym_int4_awq_candidate",
    )
    # A routed-expert container we cannot unpack must not be mistaken for the
    # packed I8 MXFP4 one: unpacking those bytes as nibbles yields
    # plausible-looking garbage rather than an error.
    assert classify_tensor("layers.2.ffn.experts.0.w1.weight", "F8_E4M3") == (
        "unknown",
        "manual_review",
    )
    assert classify_tensor("layers.2.ffn.experts.0.w1.scale", "F32") == (
        "unknown",
        "manual_review",
    )


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_requant_checkpoint_rewrites_remapped_layers_and_quant_config(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    expert_nibbles = torch.randint(0, 16, (4, 64), dtype=torch.uint8)
    expert_packed = _pack_nibbles(expert_nibbles)
    fp8_weight = torch.randn(130, 129).clamp(-2, 2).to(torch.float8_e4m3fn)
    tensors = {
        "layers.0.ffn.experts.0.w1.weight": expert_packed,
        "layers.0.ffn.experts.0.w1.scale": torch.full((4, 2), 127, dtype=torch.uint8),
        "layers.42.attn.wq_a.weight": fp8_weight,
        "layers.42.attn.wq_a.scale": torch.full((2, 2), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        "layers.42.attn.attn_sink": torch.ones(4, dtype=torch.bfloat16),
        "mtp.1.e_proj.weight": fp8_weight.clone(),
        "mtp.1.e_proj.scale": torch.full((2, 2), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
    }
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 2,
                "expert_dtype": "fp4",
            }
        )
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap=None,
    )

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["expert_dtype"] == "int4"
    assert cfg["quantization_config"]["quant_method"] == "dsv4_int"
    # The default scale mode is recorded in the checkpoint, so a served
    # checkpoint always says how its expert scales were derived.
    assert (
        cfg["quantization_config"]["config_groups"]["experts_w4a16"]["weights"][
            "scale_mode"
        ]
        == "mse"
    )
    assert cfg["num_hidden_layers"] == 2
    assert cfg["vllm"] == {
        "kernels": [
            "flash_mla.sparse_mla_decode_int8",
            "flash_mla.sparse_mla_prefill_int8",
            "vllm._custom_ops.indexer_k_quant_and_cache_int8",
            (
                "vllm.models.deepseek_v4.common.ops.fused_indexer_q"
                ".fused_indexer_q_rope_quant_int8"
            ),
            (
                "vllm.model_executor.layers.quantization.utils.humming.moe"
                ".convert_to_humming_moe_kernel_format"
            ),
            ("vllm.model_executor.layers.sparse_attn_indexer.streaming_prefill_topk"),
        ],
        "cache_type": "int8_ds_mla",
    }

    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert "layers.42.attn.wq_a.weight" not in index["weight_map"]
    assert "layers.1.attn.wq_a.weight" in index["weight_map"]

    with safe_open(dst / shard_name, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        assert "layers.42.attn.wq_a.weight" not in keys
        assert "layers.1.attn.wq_a.weight" in keys
        assert "layers.1.attn.wq_a.scale" in keys
        assert "layers.1.attn.attn_sink" in keys
        assert "mtp.1.e_proj.weight" in keys
        assert "mtp.1.e_proj.scale" in keys
        assert handle.get_tensor("layers.0.ffn.experts.0.w1.weight").dtype is torch.int8
        assert (
            handle.get_tensor("layers.0.ffn.experts.0.w1.scale").dtype is torch.bfloat16
        )
        assert handle.get_tensor("layers.1.attn.wq_a.weight").dtype is torch.int8
        assert handle.get_tensor("layers.1.attn.wq_a.scale").dtype is torch.bfloat16
        assert handle.get_tensor("mtp.1.e_proj.weight").dtype is torch.int8
        assert handle.get_tensor("mtp.1.e_proj.scale").dtype is torch.bfloat16


def test_requant_checkpoint_keep_layers_rewrites_per_layer_config(tmp_path):
    """A layer subset keeps compress_ratios and DSpark targets consistent.

    The source mirrors 0731's layout: one compress ratio per backbone layer
    followed by one per MTP stage, and DSpark targets that are the last
    backbone layers.
    """
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        f"layers.{i}.attn.attn_sink": torch.ones(4, dtype=torch.bfloat16)
        for i in range(6)
    }
    tensors.update(
        {
            f"mtp.{i}.attn.attn_sink": torch.ones(4, dtype=torch.bfloat16)
            for i in range(3)
        }
    )
    tensors["embed.weight"] = torch.ones(8, 4, dtype=torch.bfloat16)
    tensors["head.weight"] = torch.ones(8, 4, dtype=torch.bfloat16)
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 6,
                "num_nextn_predict_layers": 3,
                "expert_dtype": "fp4",
                "compress_ratios": [0, 0, 4, 128, 4, 128, 1, 2, 3],
                "dspark_target_layer_ids": [3, 4, 5],
            }
        )
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap={i: i for i in range(4)},
    )

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["num_hidden_layers"] == 4
    assert cfg["compress_ratios"] == [0, 0, 4, 128, 1, 2, 3]
    assert cfg["dspark_target_layer_ids"] == [1, 2, 3]


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_requant_checkpoint_can_preserve_mxfp4_experts_with_int8_dense(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    expert_packed = _pack_nibbles(torch.randint(0, 16, (4, 64), dtype=torch.uint8))
    expert_scale = torch.full((4, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    fp8_weight = torch.randn(128, 128).clamp(-2, 2).to(torch.float8_e4m3fn)
    tensors = {
        "layers.0.ffn.experts.0.w1.weight": expert_packed,
        "layers.0.ffn.experts.0.w1.scale": expert_scale,
        "layers.0.attn.wq_a.weight": fp8_weight,
        "layers.0.attn.wq_a.scale": torch.full((1, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
    }
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 1,
                "expert_dtype": "fp4",
            }
        )
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap=None,
        dense_int8_strategy="channel",
        expert_format="mxfp4",
    )

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["expert_dtype"] == "fp4"
    assert cfg["quantization_config"]["quant_method"] == "dsv4_mxfp4_int8"
    assert (
        cfg["quantization_config"]["config_groups"]["experts_w4a16"]["weights"][
            "scale_mode"
        ]
        == "native_e8m0"
    )

    with safe_open(dst / shard_name, framework="pt", device="cpu") as handle:
        assert torch.equal(
            handle.get_tensor("layers.0.ffn.experts.0.w1.weight"),
            expert_packed,
        )
        assert torch.equal(
            handle.get_tensor("layers.0.ffn.experts.0.w1.scale").view(torch.uint8),
            expert_scale.view(torch.uint8),
        )
        assert handle.get_tensor("layers.0.attn.wq_a.weight").dtype is torch.uint8
        assert handle.get_tensor("layers.0.attn.wq_a.scale").dtype is torch.bfloat16


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="requires torch float8 dtypes",
)
@pytest.mark.parametrize("expert_format", ["int4", "mxfp4"])
def test_requant_checkpoint_rejects_unrecognized_expert_container(
    tmp_path, expert_format
):
    """A routed-expert weight that is not the packed I8 MXFP4 container has no
    conversion: unpacking those bytes as INT4 nibbles produces
    plausible-looking garbage, and preserving them byte-for-byte produces a
    checkpoint the Marlin kernels cannot read. Fail on the tensor instead."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "layers.0.ffn.experts.0.w1.weight": torch.randn(4, 64)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn),
        "layers.0.ffn.experts.0.w1.scale": torch.full(
            (1, 1), 0.05, dtype=torch.float32
        ),
    }
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps({"architectures": ["DeepseekV4ForCausalLM"], "num_hidden_layers": 1})
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    with pytest.raises(ValueError, match="unknown tensor"):
        convert_checkpoint(
            src,
            dst,
            device="cpu",
            out_scale_dtype=torch.bfloat16,
            overwrite=False,
            layer_remap=None,
            expert_format=expert_format,
        )


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "float8_e8m0fnu"),
    reason="requires torch float8 dtypes",
)
def test_requant_checkpoint_can_reshard_layer_contiguous(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "embed.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        "layers.0.attn.wq_a.weight": torch.randn(128, 128)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn),
        "layers.0.attn.wq_a.scale": torch.ones(1, 1, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        "layers.1.attn.wq_a.weight": torch.randn(128, 128)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn),
        "layers.1.attn.wq_a.scale": torch.ones(1, 1, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        "norm.weight": torch.ones(2, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / shard_name))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV4ForCausalLM"],
                "num_hidden_layers": 2,
                "expert_dtype": "fp4",
            }
        )
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": "0"},
                "weight_map": {name: shard_name for name in tensors},
            }
        )
    )

    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap=None,
        num_output_shards=4,
    )

    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert index["metadata"]["num_output_shards"] == "4"
    assert index["weight_map"]["embed.weight"] == "model-00001-of-00004.safetensors"
    assert (
        index["weight_map"]["layers.0.attn.wq_a.weight"]
        == "model-00002-of-00004.safetensors"
    )
    assert (
        index["weight_map"]["layers.1.attn.wq_a.weight"]
        == "model-00003-of-00004.safetensors"
    )
    assert index["weight_map"]["norm.weight"] == "model-00004-of-00004.safetensors"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_int4_moe_marlin_repack_smoke():
    torch.manual_seed(2)
    num_experts = 2
    size_k = 128
    size_n = 256
    weight = torch.randint(
        0,
        256,
        (num_experts, size_n, size_k // 2),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.int8)

    repacked = Dsv4Int4MoEMethod._repack_int4_for_marlin(
        weight,
        size_n=size_n,
        size_k=size_k,
    )
    torch.accelerator.synchronize()

    assert repacked.shape[0] == num_experts
    assert repacked.dtype == torch.int32
    assert repacked.is_cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_int4_moe_marlin_repack_reuses_source_storage():
    """The repack must not allocate a second full-size tensor: the DSpark
    draft loads next to the target on the last PP rank, where a duplicated
    ~2 GiB fused expert tensor is the difference between fitting and OOM."""
    torch.manual_seed(3)
    num_experts = 4
    size_k = 256
    size_n = 512
    weight = torch.randint(
        0,
        256,
        (num_experts, size_n, size_k // 2),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.int8)

    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()

    repacked = Dsv4Int4MoEMethod._repack_int4_for_marlin(
        weight,
        size_n=size_n,
        size_k=size_k,
    )
    torch.accelerator.synchronize()

    assert repacked.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    peak_over_base = torch.accelerator.max_memory_allocated() - base
    # Scratch is one expert (transpose copy + kernel output), not all experts.
    assert peak_over_base < weight.nbytes, (
        f"repack transient {peak_over_base} bytes >= full duplicate "
        f"{weight.nbytes} bytes"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("input_dtype", [None, torch.int8])
def test_int4_moe_marlin_matches_dequant_reference(input_dtype):
    torch.manual_seed(3)
    num_experts = 2
    hidden_size = 128
    intermediate_size = 128
    group_size = 32
    m = 9
    dtype = torch.bfloat16
    device = torch.device("cuda")
    is_a_8bit = input_dtype is not None

    def make_quant_weight(shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        nibbles = torch.randint(0, 16, shape, dtype=torch.uint8, device=device)
        qweight = _pack_nibbles(nibbles).to(device)
        scales = (
            torch.rand(
                shape[0],
                shape[1] // group_size,
                dtype=torch.float32,
                device=device,
            )
            * 0.02
            + 0.001
        ).to(dtype)
        return qweight, scales

    w1_q, w1_s = zip(
        *[
            make_quant_weight((intermediate_size, hidden_size))
            for _ in range(num_experts)
        ]
    )
    w2_q, w2_s = zip(
        *[
            make_quant_weight((hidden_size, intermediate_size))
            for _ in range(num_experts)
        ]
    )
    w3_q, w3_s = zip(
        *[
            make_quant_weight((intermediate_size, hidden_size))
            for _ in range(num_experts)
        ]
    )
    w1_q = torch.stack(list(w1_q))
    w2_q = torch.stack(list(w2_q))
    w3_q = torch.stack(list(w3_q))
    w1_s = torch.stack(list(w1_s))
    w2_s = torch.stack(list(w2_s))
    w3_s = torch.stack(list(w3_s))

    w13_q = torch.cat([w1_q, w3_q], dim=1).contiguous()
    w13_s = torch.cat([w1_s, w3_s], dim=1).contiguous()
    x = torch.randn(m, hidden_size, dtype=dtype, device=device) * 0.1
    score = torch.randn(m, num_experts, dtype=torch.float32, device=device)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, dim=-1), k=2)
    topk_ids = topk_ids.to(torch.int32)

    if input_dtype == torch.int8:
        from tests.kernels.moe.utils import make_dummy_moe_config
        from vllm.config import VllmConfig
        from vllm.forward_context import set_forward_context
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.utils.import_utils import has_humming
        from vllm.v1.worker.workspace import init_workspace_manager

        if not has_humming():
            pytest.skip("requires humming for W4A8 INT8 routed experts")
        init_workspace_manager(device)
        quant_cfg = Dsv4IntConfig(
            config_groups={
                "experts_w4a16": {"weights": {"num_bits": 4, "type": "int"}},
                "linears_w8a16": {"weights": {"num_bits": 8, "type": "int"}},
            },
            vllm={"kernels": [dsv4_int_module.DENSE_EXPERTS_INT8_ACTIVATION]},
        )
        moe_cfg = make_dummy_moe_config(
            num_experts=num_experts,
            hidden_dim=hidden_size,
            intermediate_size=intermediate_size,
            experts_per_token=2,
            in_dtype=dtype,
        )
        layer = RoutedExperts(
            "model.layers.0.mlp.experts",
            dtype,
            moe_cfg,
            quant_cfg,
            expert_map_manager=SimpleNamespace(
                local_num_experts=num_experts,
                num_fused_shared_experts=0,
                placement_strategy="linear",
                expert_map=None,
                expert_mask=None,
                routing_tables=None,
                map_global_to_local=lambda index: index,
            ),
        ).to(device)
        layer.w13_weight.data.copy_(w13_q)
        layer.w13_weight_scale.data.copy_(w13_s)
        layer.w2_weight.data.copy_(w2_q)
        layer.w2_weight_scale.data.copy_(w2_s)
        method = layer.quant_method
        assert isinstance(method, Dsv4Int4MoEMethod)
        method.process_weights_after_loading(layer)
        with set_forward_context(None, VllmConfig()):
            actual = method.apply(layer, x, topk_weights, topk_ids)
    else:
        # _repack_int4_for_marlin consumes its input (in-place storage reuse);
        # clone so the dequant reference below still sees the original payload.
        w13_marlin = Dsv4Int4MoEMethod._repack_int4_for_marlin(
            w13_q.clone(),
            size_n=2 * intermediate_size,
            size_k=hidden_size,
        )
        w2_marlin = Dsv4Int4MoEMethod._repack_int4_for_marlin(
            w2_q.clone(),
            size_n=hidden_size,
            size_k=intermediate_size,
        )
        w13_scale = marlin_moe_permute_scales(
            w13_s.transpose(1, 2).contiguous(),
            size_k=hidden_size,
            size_n=2 * intermediate_size,
            group_size=group_size,
        )
        w2_scale = marlin_moe_permute_scales(
            w2_s.transpose(1, 2).contiguous(),
            size_k=intermediate_size,
            size_n=hidden_size,
            group_size=group_size,
        )
        actual = fused_marlin_moe(
            x,
            w13_marlin,
            w2_marlin,
            None,
            None,
            w13_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            quant_type_id=scalar_types.uint4b8.id,
            global_num_experts=num_experts,
            workspace=marlin_make_workspace_new(device, 4),
        )

    reference = torch.zeros_like(actual)
    for token in range(m):
        for choice in range(2):
            expert = int(topk_ids[token, choice])
            w1 = dequantize_int4_w4a16(w1_q[expert], w1_s[expert]).to(dtype)
            w2 = dequantize_int4_w4a16(w2_q[expert], w2_s[expert]).to(dtype)
            w3 = dequantize_int4_w4a16(w3_q[expert], w3_s[expert]).to(dtype)
            gate = F.linear(x[token : token + 1], w1)
            up = F.linear(x[token : token + 1], w3)
            expert_out = F.linear(F.silu(gate) * up, w2)
            reference[token : token + 1] += topk_weights[token, choice] * expert_out

    torch.accelerator.synchronize()
    # INT8 activations add per-token quant noise on top of the INT4 weight
    # error, so the W4A8 floor is lower than the W4A16 floor.
    assert _snr_db(reference, actual) > (30.0 if is_a_8bit else 45.0)


@pytest.mark.parametrize("vision_format", ["auto", "bf16"])
def test_vision_conversion_preserves_routing_and_indexes_new_scales(
    tmp_path, vision_format
):
    """Vision conversion preserves image routing and native draft metadata."""
    src, dst = tmp_path / "source", tmp_path / "converted"
    src.mkdir()
    w = torch.randn(16, 588, dtype=torch.bfloat16)
    w[0].zero_()
    tensors = {
        "vision.patch_embed.proj.weight": w,
        "vision.patch_embed.proj.bias": torch.randn(16, dtype=torch.bfloat16),
        "vision.blocks.0.norm1.weight": torch.ones(16, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias_vl": torch.arange(4, dtype=torch.bfloat16),
        "layers.0.ffn.gate.tid2eid": torch.zeros(8, 2, dtype=torch.int32),
        "image_start": torch.randn(16, dtype=torch.bfloat16),
    }
    save_file(tensors, src / "model.safetensors")
    cfg = {
        "num_hidden_layers": 1,
        "vision_n_layers": 1,
        "dspark_block_size": 5,
        "dspark_target_layer_ids": [40, 41, 42],
    }
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}
        )
    )
    convert_checkpoint(
        src,
        dst,
        device="cpu",
        out_scale_dtype=torch.bfloat16,
        overwrite=False,
        layer_remap=None,
        vision_format=vision_format,
    )
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    converted_cfg = json.loads((dst / "config.json").read_text())
    assert converted_cfg["dspark_block_size"] == 5
    assert converted_cfg["dspark_target_layer_ids"] == [40, 41, 42]
    with safe_open(dst / "model.safetensors", framework="pt") as f:
        assert set(f.keys()) == set(index["weight_map"])
        for name, value in tensors.items():
            if name != "vision.patch_embed.proj.weight":
                assert torch.equal(f.get_tensor(name), value)
        weight = f.get_tensor("vision.patch_embed.proj.weight")
        if vision_format == "auto":
            scale = f.get_tensor("vision.patch_embed.proj.weight_scale")
            assert weight.dtype == torch.int8 and scale.dtype == torch.float32
            assert torch.isfinite(scale).all() and (scale > 0).all()
            assert not weight[0].any()
            assert (
                _snr_db(
                    w,
                    weight.float()
                    * scale.repeat_interleave(32, dim=1)[:, : w.shape[1]],
                )
                > 35
            )
            assert (
                "vision_w8a8" in converted_cfg["quantization_config"]["config_groups"]
            )
        else:
            assert torch.equal(weight, w)
            assert (
                "vision_w8a8"
                not in converted_cfg["quantization_config"]["config_groups"]
            )


def test_vision_subset_keeps_native_draft_and_hash_routing_consistent():
    from tools.ampere.dsv4_requant_checkpoint import _subset_drop, _subset_slice

    assert _subset_drop("mtp.1.ffn.experts.8.w1.weight", 8, False)
    assert not _subset_drop("mtp.1.ffn.experts.7.w1.weight", 8, False)
    bias = torch.arange(256, dtype=torch.bfloat16)
    assert torch.equal(_subset_slice("mtp.1.ffn.gate.bias_vl", bias, 8), bias[:8])
    table = torch.tensor([[0, 8, 16, 24, 32, 40]], dtype=torch.int32)
    remapped = _subset_slice("layers.0.ffn.gate.tid2eid", table, 8)
    assert len(set(remapped[0].tolist())) == 6
    assert remapped.min() >= 0 and remapped.max() < 8
    assert torch.equal(table, torch.tensor([[0, 8, 16, 24, 32, 40]], dtype=torch.int32))


def test_bounded_shards_preserve_every_tensor(tmp_path):
    from tools.ampere.dsv4_requant_checkpoint import bound_shard_sizes

    tensors = {f"mtp.{i}.head.weight": torch.full((4, 4), float(i)) for i in range(3)}
    save_file(tensors, tmp_path / "draft.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "draft.safetensors" for k in tensors}})
    )
    bound_shard_sizes(tmp_path, max_bytes=128)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert len(set(index["weight_map"].values())) == 2
    assert index["metadata"]["total_size"] == 192
    for key, file in index["weight_map"].items():
        with safe_open(tmp_path / file, framework="pt") as f:
            assert torch.equal(f.get_tensor(key), tensors[key])
