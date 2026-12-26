from __future__ import annotations

import re

from typing import Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf


@ModelBase.register("LongcatFlashForCausalLM", "LongcatFlashNgramForCausalLM")
@ModelBase.example("meituan-longcat/LongCat-Flash-Chat")
class LongcatFlashModel(TextModel):
    """A decoder layer with two attention and two dense blocks, written as two layers."""
    model_arch = gguf.MODEL_ARCH.LONGCAT_FLASH

    _EXPERT_PROJ = {
        "gate_proj": gguf.MODEL_TENSOR.FFN_GATE_EXP,
        "down_proj": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
        "up_proj":   gguf.MODEL_TENSOR.FFN_UP_EXP,
    }

    _LAYER = {
        "input_layernorm.{}.weight":                gguf.MODEL_TENSOR.ATTN_NORM,
        "post_attention_layernorm.{}.weight":       gguf.MODEL_TENSOR.FFN_NORM,
        "self_attn.{}.q_a_proj.weight":             gguf.MODEL_TENSOR.ATTN_Q_A,
        "self_attn.{}.q_a_layernorm.weight":        gguf.MODEL_TENSOR.ATTN_Q_A_NORM,
        "self_attn.{}.q_b_proj.weight":             gguf.MODEL_TENSOR.ATTN_Q_B,
        "self_attn.{}.kv_a_proj_with_mqa.weight":   gguf.MODEL_TENSOR.ATTN_KV_A_MQA,
        "self_attn.{}.kv_a_layernorm.weight":       gguf.MODEL_TENSOR.ATTN_KV_A_NORM,
        "self_attn.{}.o_proj.weight":               gguf.MODEL_TENSOR.ATTN_OUT,
        "mlps.{}.gate_proj.weight":                 gguf.MODEL_TENSOR.FFN_GATE,
        "mlps.{}.down_proj.weight":                 gguf.MODEL_TENSOR.FFN_DOWN,
        "mlps.{}.up_proj.weight":                   gguf.MODEL_TENSOR.FFN_UP,
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_count = 2 * self.hparams["num_layers"]
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self._experts: dict[tuple[int, str], dict[int, Tensor]] = {}
        self._ngram: dict[str, dict[int, Tensor]] = {"embedders": {}, "post_projs": {}}

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        hp = self.hparams
        if hp.get("attention_method", "MLA") != "MLA":
            raise ValueError("LongCat Flash is supported with MLA only")
        n_zero = hp.get("zero_expert_num") or 0
        if n_zero and hp.get("zero_expert_type") != "identity":
            raise ValueError("LongCat Flash is supported with identity zero experts only")
        if hp.get("router_bias"):
            raise ValueError("LongCat Flash with a router bias is not supported")

        hp["num_hidden_layers"]   = self.block_count
        hp["num_key_value_heads"] = 1
        hp["intermediate_size"]   = hp["ffn_hidden_size"]
        hp["num_experts_per_tok"] = hp["moe_topk"]
        super().set_gguf_parameters()

        w = self.gguf_writer
        w.add_vocab_size(hp["vocab_size"])
        w.add_q_lora_rank(hp["q_lora_rank"])
        w.add_kv_lora_rank(hp["kv_lora_rank"])
        w.add_rope_dimension_count(hp["qk_rope_head_dim"])
        w.add_key_length(hp["kv_lora_rank"] + hp["qk_rope_head_dim"])
        w.add_value_length(hp["kv_lora_rank"])
        w.add_key_length_mla(hp["qk_nope_head_dim"] + hp["qk_rope_head_dim"])
        w.add_value_length_mla(hp["v_head_dim"])
        w.add_expert_feed_forward_length(hp["expert_ffn_hidden_size"])
        w.add_expert_weights_scale(hp["routed_scaling_factor"])
        w.add_expert_zero_count(n_zero)

        if (mscale := self.rope_parameters.get("mscale_all_dim")) is not None:
            if mscale != self.rope_parameters.get("mscale"):
                raise ValueError("LongCat Flash needs equal mscale and mscale_all_dim")
            w.add_rope_scaling_yarn_log_mul(mscale)

        if n_heads := self._ngram_heads():
            sizes = self._ngram_sizes()
            w.add_ple_ngram_size(hp["emb_neighbor_num"])
            w.add_ple_heads_per_ngram(hp["emb_split_num"])
            w.add_ple_eos_token_id(hp["eos_token_id"])
            w.add_ple_head_vocab_sizes(sizes)
            w.add_ple_head_offsets([sum(sizes[:i]) for i in range(n_heads)])
            w.add_embedding_length_per_layer_input(hp["hidden_size"] // n_heads)

    def _ngram_heads(self) -> int:
        return self.hparams.get("emb_split_num", 0) * (self.hparams.get("emb_neighbor_num", 1) - 1)

    def _ngram_sizes(self) -> list[int]:
        base = int(self.hparams["ngram_vocab_size_ratio"] * self.hparams["vocab_size"])
        return [base + 2 * i + 1 for i in range(self._ngram_heads())]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        # the prediction head is left out
        if item[0].startswith("model.mtp."):
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n = re.fullmatch(r"model\.ngram_embeddings\.(embedders|post_projs)\.(\d+)\.weight", name)
        if n is not None:
            found = self._ngram[n.group(1)]
            found[int(n.group(2))] = data_torch
            if len(found) == self._ngram_heads():
                parts = [found[i] for i in range(len(found))]
                found.clear()
                if n.group(1) == "embedders":
                    if [p.shape[0] for p in parts] != self._ngram_sizes():
                        raise ValueError("unexpected sizes of the n-gram embedding tables")
                    yield self.format_tensor_name(gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD), torch.cat(parts, dim=0)
                else:
                    yield self.format_tensor_name(gguf.MODEL_TENSOR.PER_LAYER_MODEL_PROJ), torch.cat(parts, dim=1)
            return

        m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
        if m is None:
            yield from super().modify_tensors(data_torch, name, bid)
            return

        hp = self.hparams
        layer, rest = 2 * int(m.group(1)), m.group(2)

        if rest == "mlp.router.classifier.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, layer), data_torch
            return
        if rest in ("mlp.router.e_score_correction_bias", "mlp.router.e_score_correction.bias"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_EXP_PROBS_B, layer, ".bias"), data_torch
            return

        e = re.fullmatch(r"mlp\.experts\.(\d+)\.(\w+)\.weight", rest)
        if e is not None:
            key = (layer, e.group(2))
            found = self._experts.setdefault(key, {})
            found[int(e.group(1))] = data_torch
            if len(found) == hp["n_routed_experts"]:
                del self._experts[key]
                stacked = torch.stack([found[i] for i in range(len(found))], dim=0)
                yield self.format_tensor_name(self._EXPERT_PROJ[key[1]], layer), stacked
            return

        part = re.search(r"\.([01])\.", rest)
        if part is None:
            raise ValueError(f"unexpected LongCat Flash tensor {name}")
        layer += int(part.group(1))
        rest = rest[:part.start(1)] + "{}" + rest[part.end(1):]

        if rest == "self_attn.{}.kv_b_proj.weight":
            n_head, n_v, n_k = hp["num_attention_heads"], hp["v_head_dim"], hp["qk_nope_head_dim"]
            k_b, v_b = data_torch.view(n_head, n_k + n_v, data_torch.shape[-1]).split([n_k, n_v], dim=1)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K_B, layer), k_b.transpose(1, 2)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V_B, layer), v_b
            return

        # the latents are scaled right after their norms
        if rest == "self_attn.{}.q_a_layernorm.weight" and hp.get("mla_scale_q_lora"):
            data_torch = data_torch * (hp["hidden_size"] / hp["q_lora_rank"]) ** 0.5
        elif rest == "self_attn.{}.kv_a_layernorm.weight" and hp.get("mla_scale_kv_lora"):
            data_torch = data_torch * (hp["hidden_size"] / hp["kv_lora_rank"]) ** 0.5

        yield self.format_tensor_name(self._LAYER[rest], layer), data_torch

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts:
            raise ValueError(f"Unprocessed experts: {sorted(self._experts)}")
        if any(self._ngram.values()):
            raise ValueError("Unprocessed n-gram embeddings")
