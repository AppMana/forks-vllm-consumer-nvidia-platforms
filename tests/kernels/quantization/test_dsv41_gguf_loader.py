# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real GGUF routing and fail-before-write parameter coverage checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.model_loader.dsv41_gguf_loader import load_plain_parameters


@pytest.mark.parametrize("mode", list(CUDAGraphMode))
def test_disk_engram_graph_mode_checked_before_model_allocation(monkeypatch, mode):
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.model_loader.dsv41_gguf_loader import Dsv41GGUFModelLoader

    loader = Dsv41GGUFModelLoader.__new__(Dsv41GGUFModelLoader)
    loader.files = ()
    loader.mmproj_file = None
    config = SimpleNamespace(
        quant_config=SimpleNamespace(files=(), engram_source=object()),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
    )
    model_config = SimpleNamespace(multimodal_config=None)
    model = torch.nn.Module()
    calls = []

    def create(*args, **kwargs):
        calls.append(True)
        return model

    monkeypatch.setattr(BaseModelLoader, "create_model", create)
    if mode.has_full_cudagraphs():
        with pytest.raises(ValueError, match="eager lookup boundary"):
            loader.create_model(config, model_config)
        assert not calls
    else:
        assert loader.create_model(config, model_config) is model
        assert calls == [True]


@pytest.fixture(autouse=True)
def local_parameter_rank(monkeypatch):
    from vllm.model_executor import parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )


def parameter(module, name, shape, dtype=torch.float32):
    module.register_parameter(
        name,
        torch.nn.Parameter(torch.full(shape, -999.0, dtype=dtype), requires_grad=False),
    )


def fixture(tmp_path, *, missing_gate=False, unknown=False):
    import gguf
    from b12x.loader.gguf_dense import index_dense

    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.norm = torch.nn.Module()
    parameter(root.model.norm, "weight", (4,), torch.bfloat16)
    layer = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList([layer])
    parameter(layer, "hc_attn_base", (3,))
    layer.attn = torch.nn.Module()
    parameter(layer.attn, "attn_sink", (3,))
    layer.attn.compressor = torch.nn.Module()
    layer.attn.compressor.fused_wkv_wgate = MergedColumnParallelLinear(
        4, [2, 2], bias=False, params_dtype=torch.bfloat16, disable_tp=True
    )
    layer.attn.compressor.fused_wkv_wgate.weight.data.fill_(-999)
    layer.engram = torch.nn.Module()
    parameter(layer.engram, "q_weight", (2, 4), torch.bfloat16)
    parameter(layer.engram, "k_weight", (2, 4), torch.bfloat16)
    root.compact = torch.nn.Module()
    path = tmp_path / "plain.gguf"
    writer = gguf.GGUFWriter(path, "deepseek41")
    data = {
        "output_norm.weight": np.arange(1, 5, dtype=np.float32),
        "blk.0.hc_attn_base.weight": np.array([0.001, 0.004, -0.7], dtype=np.float32),
        "blk.0.attn_sinks.weight": np.arange(4, dtype=np.float32),
        "blk.0.engram_gate.weight": np.full(
            (2, 4), np.float32(1.0078125) ** 2, dtype=np.float32
        ),
    }
    for name, value in data.items():
        writer.add_tensor(name, value)
    for name, value in [("kv", 2.0), ("gate", 3.0)]:
        if name == "gate" and missing_gate:
            continue
        raw = torch.full((2, 4), value, dtype=torch.bfloat16).view(torch.uint8).numpy()
        writer.add_tensor(
            f"blk.0.attn_compressor_{name}.weight",
            raw,
            raw_dtype=gguf.GGMLQuantizationType.BF16,
        )
    raw = np.zeros((8, 8 * 34), dtype=np.uint8)
    writer.add_tensor(
        "token_embd.weight", raw, raw_dtype=gguf.GGMLQuantizationType.Q8_0
    )
    if unknown:
        writer.add_tensor("mystery.weight", np.zeros(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    root.compact.quant_method = SimpleNamespace(
        source=index_dense([path])["token_embd.weight"]
    )
    return root, path, data


def test_load_exact_plain_parameters(tmp_path, default_vllm_config):
    model, path, data = fixture(tmp_path)
    before = {name: p.clone() for name, p in model.named_parameters()}
    preflight = load_plain_parameters(
        model, [path], tp_rank=1, tp_size=2, audit_only=True
    )
    assert not preflight["weights_loaded"]
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())
    audit = load_plain_parameters(model, [path], tp_rank=1, tp_size=2)
    layer = model.model.layers[0]
    assert layer.engram.q_weight.dtype == torch.float32
    assert torch.equal(
        layer.engram.q_weight, torch.from_numpy(data["blk.0.engram_gate.weight"])
    )
    assert not torch.equal(
        layer.engram.q_weight, layer.engram.q_weight.bfloat16().float()
    )
    assert torch.equal(layer.engram.k_weight, torch.ones_like(layer.engram.k_weight))
    assert layer.attn.attn_sink.tolist() == [2.0, 3.0, -float("inf")]
    fused = layer.attn.compressor.fused_wkv_wgate.weight
    assert torch.equal(fused[:2], torch.full_like(fused[:2], 2))
    assert torch.equal(fused[2:], torch.full_like(fused[2:], 3))
    assert audit["compact_tensors"] == ["token_embd.weight"]
    assert set(audit["parameters"]) == set(dict(model.named_parameters()))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"missing_gate": True}, "Incomplete merged"),
        ({"unknown": True}, "Unmapped GGUF"),
    ],
)
def test_preflight_rejects_before_writing(tmp_path, default_vllm_config, kwargs, error):
    model, path, _ = fixture(tmp_path, **kwargs)
    before = {name: p.clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match=error):
        load_plain_parameters(model, [path], tp_rank=0, tp_size=2)
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])


def test_pp_missing_and_proxy_layer_loading(tmp_path, default_vllm_config):
    import gguf

    from vllm.model_executor.models.utils import PPMissingLayer

    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.start_layer = 1
    root.model.end_layer = 2
    root.model.embed_tokens = PPMissingLayer()
    root.model.norm = PPMissingLayer()
    root.lm_head = PPMissingLayer()

    proxy = torch.nn.Module()
    proxy.attn = torch.nn.Module()
    proxy.attn.indexer = torch.nn.Module()
    proxy.attn.indexer.wk = torch.nn.Module()
    parameter(proxy.attn.indexer.wk, "weight", (4, 4), torch.bfloat16)
    proxy.attn.indexer.k_norm = torch.nn.Module()
    parameter(proxy.attn.indexer.k_norm, "weight", (4,), torch.bfloat16)

    layer1 = torch.nn.Module()
    parameter(layer1, "hc_attn_base", (3,))

    root.model.layers = torch.nn.ModuleList([proxy, layer1])

    path = tmp_path / "pp.gguf"
    writer = gguf.GGUFWriter(path, "deepseek41")
    writer.add_tensor(
        "token_embd.weight",
        np.zeros((8, 8 * 34), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "output.weight",
        np.zeros((8, 8 * 34), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor("output_norm.weight", np.arange(1, 5, dtype=np.float32))
    writer.add_tensor(
        "blk.0.hc_attn_base.weight", np.array([1.0, 2.0, 3.0], dtype=np.float32)
    )
    writer.add_tensor(
        "blk.0.attn_q_a.weight",
        np.zeros((8, 8 * 34), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "blk.0.ffn_gate_exps.weight",
        np.zeros((2, 8, 8 * 34), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "blk.0.indexer.attn_k.weight",
        torch.full((4, 4), 5.0, dtype=torch.bfloat16).view(torch.uint8).numpy(),
        raw_dtype=gguf.GGMLQuantizationType.BF16,
    )
    writer.add_tensor(
        "blk.0.indexer.k_norm.weight",
        np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32),
    )
    writer.add_tensor(
        "blk.1.hc_attn_base.weight",
        np.array([0.25, 0.5, -0.75], dtype=np.float32),
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    audit = load_plain_parameters(root, [path], tp_rank=0, tp_size=1)
    assert set(audit["parameters"]) == {
        "model.layers.0.attn.indexer.wk.weight",
        "model.layers.0.attn.indexer.k_norm.weight",
        "model.layers.1.hc_attn_base",
    }
    assert torch.equal(
        proxy.attn.indexer.wk.weight,
        torch.full((4, 4), 5.0, dtype=torch.bfloat16),
    )
    assert torch.equal(
        proxy.attn.indexer.k_norm.weight,
        torch.tensor([1.5, 2.5, 3.5, 4.5], dtype=torch.bfloat16),
    )
    assert torch.equal(
        layer1.hc_attn_base,
        torch.tensor([0.25, 0.5, -0.75], dtype=torch.float32),
    )


def _vision_config():
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    return DeepseekV41Config(
        text_config={"hidden_size": 64},
        vision_config={
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 128,
            "patch_size": 4,
            "rope_theta": 10000,
            "downsample_ratio": 2,
            "max_image_tokens": 64,
        },
    )


def _patch_vision_tp(monkeypatch, rank, size):
    from vllm import distributed
    from vllm.model_executor import parameter as parameter_module
    from vllm.model_executor.layers import linear as linear_module
    from vllm.model_executor.models import vision as vision_module
    from vllm.models.deepseek_v4.common import vision as dsv4_vision_module

    for module in (
        parameter_module,
        linear_module,
        vision_module,
        dsv4_vision_module,
        distributed,
    ):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )


def _vision_model(cfg):
    from vllm.models.deepseek_v4.common.vision import (
        DeepseekV4Aligner,
        DeepseekV4ViT,
    )

    class VisionRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = DeepseekV4ViT(cfg)
            self.aligner = DeepseekV4Aligner(cfg)
            for name in ("image_start", "image_end", "image_newline"):
                self.register_parameter(
                    name,
                    torch.nn.Parameter(
                        torch.zeros(cfg.hidden_size, dtype=torch.bfloat16),
                        requires_grad=False,
                    ),
                )
            self.to(dtype=torch.bfloat16)
            with torch.no_grad():
                for param in self.parameters():
                    param.fill_(-999)

    return VisionRoot()


def _pattern(shape, base, dtype):
    size = 1
    for dim in shape:
        size *= dim
    return ((torch.arange(size) % 8) + base).reshape(shape).to(dtype)


def _mmproj_tensors(cfg):
    d = cfg.vision_dim
    p = cfg.vision_patch_size
    inter = cfg.vision_inter_dim
    h = cfg.hidden_size
    r = cfg.vision_downsample_ratio
    bf16 = torch.bfloat16
    f32 = torch.float32
    return {
        "v.patch_embd.weight": _pattern((d, 3, p, p), 1, bf16),
        "v.patch_embd.bias": _pattern((d,), 2, bf16),
        "v.post_ln.weight": _pattern((d,), 3, f32),
        "v.image_newline": _pattern((h,), 4, f32),
        "v.token_embd.img_start": _pattern((h,), 5, f32),
        "v.token_embd.img_end": _pattern((h,), 6, f32),
        "mm.1.weight": _pattern((h, d * r * r), 7, bf16),
        "mm.1.bias": _pattern((h,), 8, bf16),
        "mm.2.weight": _pattern((h, h), 9, bf16),
        "mm.2.bias": _pattern((h,), 10, bf16),
        "v.blk.0.ln1.weight": _pattern((d,), 11, f32),
        "v.blk.0.ln2.weight": _pattern((d,), 12, f32),
        "v.blk.0.attn_qkv.weight": _pattern((3 * d, d), 13, bf16),
        "v.blk.0.attn_qkv.bias": _pattern((3 * d,), 14, bf16),
        "v.blk.0.attn_out.weight": _pattern((d, d), 15, bf16),
        "v.blk.0.attn_out.bias": _pattern((d,), 16, bf16),
        "v.blk.0.ffn_gate.weight": _pattern((inter, d), 17, bf16),
        "v.blk.0.ffn_up.weight": _pattern((inter, d), 18, bf16),
        "v.blk.0.ffn_down.weight": _pattern((d, inter), 19, bf16),
    }


def _write_mmproj(path, cfg, *, missing=None, unknown=False, bad_shape=None):
    import gguf

    tensors = _mmproj_tensors(cfg)
    if bad_shape is not None:
        tensors[bad_shape] = torch.zeros((7, 5), dtype=torch.bfloat16)
    writer = gguf.GGUFWriter(path, "deepseek41")
    for name, tensor in tensors.items():
        if name == missing:
            continue
        if tensor.dtype == torch.bfloat16:
            writer.add_tensor(
                name,
                tensor.view(torch.uint8).numpy(),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        else:
            writer.add_tensor(name, tensor.numpy())
    if unknown:
        writer.add_tensor("v.mystery.weight", np.zeros(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def _expected_vision_parameters(tensors, cfg):
    d = cfg.vision_dim
    return {
        "vision.patch_embed.proj.weight": tensors["v.patch_embd.weight"].reshape(d, -1),
        "vision.patch_embed.proj.bias": tensors["v.patch_embd.bias"],
        "vision.norm.weight": tensors["v.post_ln.weight"],
        "vision.blocks.0.norm1.weight": tensors["v.blk.0.ln1.weight"],
        "vision.blocks.0.norm2.weight": tensors["v.blk.0.ln2.weight"],
        "vision.blocks.0.attn.wqkv.weight": tensors["v.blk.0.attn_qkv.weight"],
        "vision.blocks.0.attn.wqkv.bias": tensors["v.blk.0.attn_qkv.bias"],
        "vision.blocks.0.attn.wo.weight": tensors["v.blk.0.attn_out.weight"],
        "vision.blocks.0.attn.wo.bias": tensors["v.blk.0.attn_out.bias"],
        "vision.blocks.0.mlp.w1.weight": torch.cat(
            [tensors["v.blk.0.ffn_gate.weight"], tensors["v.blk.0.ffn_up.weight"]]
        ),
        "vision.blocks.0.mlp.w2.weight": tensors["v.blk.0.ffn_down.weight"],
        "aligner.w1.weight": tensors["mm.1.weight"],
        "aligner.w1.bias": tensors["mm.1.bias"],
        "aligner.w2.weight": tensors["mm.2.weight"],
        "aligner.w2.bias": tensors["mm.2.bias"],
        "image_start": tensors["v.token_embd.img_start"],
        "image_end": tensors["v.token_embd.img_end"],
        "image_newline": tensors["v.image_newline"],
    }


def test_load_vision_parameters_from_mmproj(tmp_path, default_vllm_config, monkeypatch):
    from vllm.model_executor.model_loader.dsv41_gguf_loader import (
        load_vision_parameters,
    )

    _patch_vision_tp(monkeypatch, 0, 1)
    cfg = _vision_config()
    model = _vision_model(cfg)
    path = tmp_path / "mmproj.gguf"
    tensors = _write_mmproj(path, cfg)
    expected = _expected_vision_parameters(tensors, cfg)
    before = {name: p.clone() for name, p in model.named_parameters()}

    preflight = load_vision_parameters(
        model, path, tp_rank=0, tp_size=1, audit_only=True
    )
    assert not preflight["weights_loaded"]
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())

    audit = load_vision_parameters(model, path, tp_rank=0, tp_size=1)
    params = dict(model.named_parameters())
    for name, value in expected.items():
        assert torch.equal(params[name], value.to(torch.bfloat16)), name
    assert audit["weights_loaded"]
    assert audit["vision_tensors"] == sorted(tensors)
    assert set(audit["vision_parameters"]) == set(expected)


def test_load_vision_parameters_shards_tp2(tmp_path, default_vllm_config, monkeypatch):
    from vllm.model_executor.model_loader.dsv41_gguf_loader import (
        load_vision_parameters,
    )

    rank, size = 1, 2
    _patch_vision_tp(monkeypatch, rank, size)
    cfg = _vision_config()
    model = _vision_model(cfg)
    path = tmp_path / "mmproj.gguf"
    tensors = _write_mmproj(path, cfg)

    load_vision_parameters(model, path, tp_rank=rank, tp_size=size)
    params = dict(model.named_parameters())

    def qkv_shard(full):
        return torch.cat([part.chunk(size, dim=0)[rank] for part in full.chunk(3)])

    qkv = tensors["v.blk.0.attn_qkv.weight"]
    qkv_bias = tensors["v.blk.0.attn_qkv.bias"]
    gate = tensors["v.blk.0.ffn_gate.weight"]
    up = tensors["v.blk.0.ffn_up.weight"]
    assert torch.equal(params["vision.blocks.0.attn.wqkv.weight"], qkv_shard(qkv))
    assert torch.equal(params["vision.blocks.0.attn.wqkv.bias"], qkv_shard(qkv_bias))
    assert torch.equal(
        params["vision.blocks.0.attn.wo.weight"],
        tensors["v.blk.0.attn_out.weight"].chunk(size, dim=1)[rank],
    )
    assert torch.equal(
        params["vision.blocks.0.attn.wo.bias"], tensors["v.blk.0.attn_out.bias"]
    )
    assert torch.equal(
        params["vision.blocks.0.mlp.w1.weight"],
        torch.cat([gate.chunk(size, dim=0)[rank], up.chunk(size, dim=0)[rank]], dim=0),
    )
    assert torch.equal(
        params["vision.blocks.0.mlp.w2.weight"],
        tensors["v.blk.0.ffn_down.weight"].chunk(size, dim=1)[rank],
    )
    assert torch.equal(
        params["aligner.w1.weight"], tensors["mm.1.weight"].chunk(size, dim=0)[rank]
    )
    assert torch.equal(
        params["aligner.w1.bias"], tensors["mm.1.bias"].chunk(size, dim=0)[rank]
    )
    assert torch.equal(
        params["aligner.w2.weight"], tensors["mm.2.weight"].chunk(size, dim=1)[rank]
    )
    assert torch.equal(params["aligner.w2.bias"], tensors["mm.2.bias"])
    assert torch.equal(
        params["vision.patch_embed.proj.weight"],
        tensors["v.patch_embd.weight"].reshape(cfg.vision_dim, -1),
    )
    assert torch.equal(
        params["image_start"], tensors["v.token_embd.img_start"].to(torch.bfloat16)
    )


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"missing": "v.blk.0.attn_out.weight"}, "missing from mmproj"),
        ({"unknown": True}, "Unmapped vision GGUF"),
        ({"bad_shape": "v.blk.0.attn_out.weight"}, "shape disagrees"),
    ],
)
def test_load_vision_parameters_rejects_before_writing(
    tmp_path, default_vllm_config, monkeypatch, kwargs, error
):
    from vllm.model_executor.model_loader.dsv41_gguf_loader import (
        load_vision_parameters,
    )

    _patch_vision_tp(monkeypatch, 0, 1)
    cfg = _vision_config()
    model = _vision_model(cfg)
    path = tmp_path / "mmproj.gguf"
    _write_mmproj(path, cfg, **kwargs)
    before = {name: p.clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match=error):
        load_vision_parameters(model, path, tp_rank=0, tp_size=1)
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())


def _loader(gguf_files, mmproj_file=None):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.dsv41_gguf_loader import (
        Dsv41GGUFModelLoader,
    )

    extra = {"gguf_files": [str(path) for path in gguf_files]}
    if mmproj_file is not None:
        extra["mmproj_file"] = str(mmproj_file)
    return Dsv41GGUFModelLoader(LoadConfig(model_loader_extra_config=extra))


def _loader_config(loader):
    return SimpleNamespace(
        quant_config=SimpleNamespace(files=loader.files, engram_source=None),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )


def test_loader_requires_mmproj_when_images_enabled(tmp_path, monkeypatch):
    from vllm.config import MultiModalConfig
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    text = tmp_path / "text.gguf"
    text.touch()
    loader = _loader([text])
    config = _loader_config(loader)
    model_config = SimpleNamespace(
        multimodal_config=MultiModalConfig(limit_per_prompt={"image": 1})
    )
    calls = []

    def create(*args, **kwargs):
        calls.append(True)
        return torch.nn.Module()

    monkeypatch.setattr(BaseModelLoader, "create_model", create)
    with pytest.raises(ValueError, match="mmproj"):
        loader.create_model(config, model_config)
    assert not calls


def test_loader_rejects_mmproj_when_images_disabled(tmp_path, monkeypatch):
    from vllm.config import MultiModalConfig
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.models.utils import StageMissingLayer

    text = tmp_path / "text.gguf"
    text.touch()
    loader = _loader([text], tmp_path / "mmproj.gguf")
    config = _loader_config(loader)
    model_config = SimpleNamespace(
        multimodal_config=MultiModalConfig(limit_per_prompt={"image": 0})
    )
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.vision = StageMissingLayer("vision")
    monkeypatch.setattr(BaseModelLoader, "create_model", lambda *args, **kwargs: model)
    with pytest.raises(ValueError, match="positive image limit"):
        loader.create_model(config, model_config)


def test_loader_accepts_mmproj_when_images_enabled(tmp_path, monkeypatch):
    from vllm.config import MultiModalConfig
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    text = tmp_path / "text.gguf"
    text.touch()
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.touch()
    loader = _loader([text], mmproj)
    config = _loader_config(loader)
    model_config = SimpleNamespace(
        multimodal_config=MultiModalConfig(limit_per_prompt={"image": 1})
    )
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.vision = torch.nn.Module()
    model.aligner = torch.nn.Module()
    for name in ("image_start", "image_end", "image_newline"):
        model.register_parameter(
            name,
            torch.nn.Parameter(
                torch.zeros(64, dtype=torch.bfloat16), requires_grad=False
            ),
        )
    calls = []

    def create(*args, **kwargs):
        calls.append(True)
        return model

    monkeypatch.setattr(BaseModelLoader, "create_model", create)
    assert loader.create_model(config, model_config) is model
    assert calls == [True]
    loader.download_model(None)
    mmproj.unlink()
    with pytest.raises(FileNotFoundError):
        loader.download_model(None)


def test_loader_loads_text_and_vision_weights(
    tmp_path, default_vllm_config, monkeypatch
):
    from vllm.models.deepseek_v4.common.vision import (
        DeepseekV4Aligner,
        DeepseekV4ViT,
    )

    _patch_vision_tp(monkeypatch, 0, 2)
    model, text_path, data = fixture(tmp_path)
    cfg = _vision_config()
    model.vision = DeepseekV4ViT(cfg).to(dtype=torch.bfloat16)
    model.aligner = DeepseekV4Aligner(cfg).to(dtype=torch.bfloat16)
    for name in ("image_start", "image_end", "image_newline"):
        model.register_parameter(
            name,
            torch.nn.Parameter(
                torch.zeros(cfg.hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            ),
        )
    mmproj_path = tmp_path / "mmproj.gguf"
    tensors = _write_mmproj(mmproj_path, cfg)
    loader = _loader([text_path], mmproj_path)

    loader.load_weights(model, None)
    assert torch.equal(
        model.model.layers[0].engram.q_weight,
        torch.from_numpy(data["blk.0.engram_gate.weight"]),
    )
    assert torch.equal(
        model.vision.patch_embed.proj.weight,
        tensors["v.patch_embd.weight"].reshape(cfg.vision_dim, -1),
    )
    assert torch.equal(
        model.aligner.w1.weight, tensors["mm.1.weight"].chunk(2, dim=0)[0]
    )
    assert torch.equal(
        model.image_start, tensors["v.token_embd.img_start"].to(torch.bfloat16)
    )
    assert set(model.gguf_load_audit["vision_tensors"]) == set(tensors)
    assert (
        "vision.patch_embed.proj.weight" in model.gguf_load_audit["vision_parameters"]
    )
