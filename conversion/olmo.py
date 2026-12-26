from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf

from .llama import LlamaModel


@ModelBase.register("OlmoForCausalLM")
@ModelBase.register("OLMoForCausalLM")
@ModelBase.example("allenai/OLMo-1.7-7B-hf")
class OlmoModel(TextModel):
    model_arch = gguf.MODEL_ARCH.OLMO

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_layer_norm_eps(1e-5)
        clip_qkv = self.hparams.get("clip_qkv")
        if clip_qkv is not None:
            self.gguf_writer.add_clamp_kqv(clip_qkv)

    # Same as super class, but permuting q_proj, k_proj
    # Copied from: LlamaModel
    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        if name.endswith("q_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith("k_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("SeedOssForCausalLM")
@ModelBase.example("ByteDance-Seed/Seed-OSS-36B-Instruct")
class SeedOssModel(TextModel):
    model_arch = gguf.MODEL_ARCH.SEED_OSS


@ModelBase.register("Olmo2ForCausalLM")
@ModelBase.register("Olmo3ForCausalLM")
@ModelBase.example("allenai/OLMo-2-1124-7B-Instruct", "allenai/Olmo-3-7B-Instruct")
class Olmo2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.OLMO2

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        if "sliding_window" in self.hparams:
            self.gguf_writer.add_sliding_window(self.hparams["sliding_window"])

            sliding_window_pattern = []
            if "layer_types" in self.hparams:
                sliding_window_pattern = [t == "sliding_attention" for t in self.hparams["layer_types"]]
            else:
                # Olmo2 does not use sliding window attention.
                # Olmo3 defaults to using sliding window for all layers except every 4th.
                for i in range(self.hparams["num_hidden_layers"]):
                    sliding_window_pattern.append((i + 1) % 4 != 0)

            self.gguf_writer.add_sliding_window_pattern(sliding_window_pattern)


@ModelBase.register("OlmoHybridForCausalLM")
@ModelBase.example("allenai/Olmo-Hybrid-7B")
class OlmoHybridModel(TextModel):
    model_arch = gguf.MODEL_ARCH.OLMO_HYBRID

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._convs: dict[int, dict[str, Tensor]] = {}

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        if not hp.get("linear_allow_neg_eigval", True):
            raise ValueError("Olmo Hybrid without linear_allow_neg_eigval is not supported")

        w = self.gguf_writer
        w.add_recurrent_layers([t == "linear_attention" for t in hp["layer_types"]])
        w.add_ssm_conv_kernel(hp["linear_conv_kernel_dim"])
        w.add_ssm_inner_size(hp["linear_num_value_heads"] * hp["linear_value_head_dim"])
        w.add_ssm_state_size(hp["linear_key_head_dim"])
        w.add_ssm_time_step_rank(hp["linear_num_value_heads"])
        w.add_ssm_group_count(hp["linear_num_key_heads"])
        if self.rope_parameters.get("rope_theta") is None:
            w.add_rope_dimension_count(0)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        import torch

        T = gguf.MODEL_TENSOR
        if bid is None:
            yield from super().modify_tensors(data_torch, name, bid)
            return

        linear = self.hparams["layer_types"][bid] == "linear_attention"
        leaf = name.split(f"layers.{bid}.", 1)[1]

        if leaf == "linear_attn.A_log":
            yield self.format_tensor_name(T.SSM_A, bid, ""), -torch.exp(data_torch.float())
        elif leaf == "linear_attn.dt_bias":
            yield self.format_tensor_name(T.SSM_DT, bid, ".bias"), data_torch
        elif leaf in ("linear_attn.q_conv1d.weight", "linear_attn.k_conv1d.weight", "linear_attn.v_conv1d.weight"):
            # one depthwise convolution over the concatenated q, k and v
            convs = self._convs.setdefault(bid, {})
            convs[leaf[len("linear_attn.")]] = data_torch.squeeze(1)
            if len(convs) == 3:
                yield self.format_tensor_name(T.SSM_CONV1D, bid), torch.cat([convs[p] for p in "qkv"], dim=0)
        else:
            # post_attention_layernorm is the norm before the MLP in a linear layer, and after the attention in the others
            tensor = {
                "linear_attn.q_proj.weight":          T.ATTN_Q,
                "linear_attn.k_proj.weight":          T.ATTN_K,
                "linear_attn.v_proj.weight":          T.ATTN_V,
                "linear_attn.a_proj.weight":          T.SSM_ALPHA,
                "linear_attn.b_proj.weight":          T.SSM_BETA,
                "linear_attn.g_proj.weight":          T.ATTN_GATE,
                "linear_attn.o_proj.weight":          T.ATTN_OUT,
                "linear_attn.o_norm.weight":          T.SSM_NORM,
                "input_layernorm.weight":             T.ATTN_NORM,
                "post_attention_layernorm.weight":    T.FFN_NORM if linear else T.ATTN_POST_NORM,
                "post_feedforward_layernorm.weight":  T.FFN_POST_NORM,
            }.get(leaf)
            if tensor is None:
                yield from super().modify_tensors(data_torch, name, bid)
            else:
                yield self.format_tensor_name(tensor, bid), data_torch


@ModelBase.register("OlmoeForCausalLM")
@ModelBase.example("allenai/OLMoE-1B-7B-0924")
class OlmoeModel(TextModel):
    model_arch = gguf.MODEL_ARCH.OLMOE

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_layer_norm_rms_eps(1e-5)

    _experts: list[dict[str, Tensor]] | None = None

    # Copied from: Qwen2MoeModel
    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # process the experts separately
        if name.find("experts") != -1:
            n_experts = self.find_hparam(["num_local_experts", "num_experts"])
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                # merge the experts into a single 3d tensor
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = torch.stack(datas, dim=0)

                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"

                    yield from super().modify_tensors(data_torch, merged_name, bid)
                return
            else:
                return

        yield from super().modify_tensors(data_torch, name, bid)

    # Copied from: Qwen2MoeModel
    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@ModelBase.register("FlexOlmoForCausalLM")
@ModelBase.example("allenai/FlexOlmo-7x7B-1T")
class FlexOlmoModel(OlmoeModel):
    model_arch = gguf.MODEL_ARCH.OLMOE

    def set_gguf_parameters(self):
        TextModel.set_gguf_parameters(self)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        for suffix, tensor in (
            (".post_attention_layernorm.weight",   gguf.MODEL_TENSOR.ATTN_POST_NORM),
            (".post_feedforward_layernorm.weight", gguf.MODEL_TENSOR.FFN_POST_NORM),
        ):
            if name.endswith(suffix):
                yield self.format_tensor_name(tensor, bid), data_torch
                return
        yield from super().modify_tensors(data_torch, name, bid)
