from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf
from .qwen import Qwen3Model


def _is_molmo2(dir_model: Path) -> bool:
    path = dir_model / "config.json"
    return path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("model_type") == "molmo2"


@ModelBase.register_hparams_loader(_is_molmo2)
def _load_molmo2(dir_model: Path) -> dict[str, Any]:
    # recent transformers rename the keys of the published config
    return json.loads((dir_model / "config.json").read_text(encoding="utf-8"))


@ModelBase.register("Molmo2ForConditionalGeneration")
@ModelBase.example("allenai/Molmo2-8B", "allenai/Molmo2-4B")
class Molmo2Model(Qwen3Model):
    """Qwen3 with fused projections, the tokens around an image are embedded by the mmproj file"""
    model_arch = gguf.MODEL_ARCH.QWEN3

    _RENAMES = {
        "attn_norm":          "input_layernorm",
        "ff_norm":            "post_attention_layernorm",
        "mlp.ff_out":         "mlp.down_proj",
        "self_attn.attn_out": "self_attn.o_proj",
        "self_attn.q_norm":   "self_attn.q_norm",
        "self_attn.k_norm":   "self_attn.k_norm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hparams["qk_norm_type"] != "qwen3" or self.hparams["norm_after"] or self.hparams.get("rope_scaling"):
            raise NotImplementedError("Only the Molmo2 models built on Qwen3 are supported")
        self.hparams["rms_norm_eps"] = self.hparams["layer_norm_eps"]

    def set_vocab(self):
        # the output layer does not have the additional tokens, they are never generated
        n_vocab = self.hparams["vocab_size"]
        self.hparams["vocab_size"] = n_vocab + self.hparams["additional_vocab_size"]
        tokens, toktypes, tokpre = self.get_vocab_base()
        self.hparams["vocab_size"] = n_vocab
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens[:n_vocab])
        self.gguf_writer.add_token_types(toktypes[:n_vocab])
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True, n_vocab=n_vocab)
        # the processor always puts the bos token first
        special_vocab.add_special_token["bos"] = True
        special_vocab.add_to_gguf(self.gguf_writer)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        if name.startswith("model.vision_backbone.") or name == "model.transformer.wte.new_embedding":
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "model.transformer.wte.embedding":
            yield from super().modify_tensors(data_torch, "model.embed_tokens.weight", bid)
        elif name == "model.transformer.ln_f.weight":
            yield from super().modify_tensors(data_torch, "model.norm.weight", bid)
        elif name.startswith("model.transformer.blocks."):
            assert bid is not None
            prefix = f"model.layers.{bid}."
            part = name.removeprefix(f"model.transformer.blocks.{bid}.").removesuffix(".weight")
            if part == "self_attn.att_proj":
                n_head, n_kv, d_head = (self.hparams[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
                parts = data_torch.split([n_head * d_head, n_kv * d_head, n_kv * d_head], dim=0)
                for key, data in zip(("q_proj", "k_proj", "v_proj"), parts):
                    yield from super().modify_tensors(data, f"{prefix}self_attn.{key}.weight", bid)
            elif part == "mlp.ff_proj":
                # the second half is the gate
                up, gate = data_torch.chunk(2, dim=0)
                yield from super().modify_tensors(up, f"{prefix}mlp.up_proj.weight", bid)
                yield from super().modify_tensors(gate, f"{prefix}mlp.gate_proj.weight", bid)
            else:
                yield from super().modify_tensors(data_torch, f"{prefix}{self._RENAMES[part]}.weight", bid)
        else:
            yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("Molmo2ForConditionalGeneration")
@ModelBase.example("allenai/Molmo2-8B", "allenai/Molmo2-4B")
class Molmo2VisionModel(MmprojModel):
    _VIT = "model.vision_backbone.image_vit."
    _BLOCKS = {
        "attention.wq":    gguf.MODEL_TENSOR.V_ENC_ATTN_Q,
        "attention.wk":    gguf.MODEL_TENSOR.V_ENC_ATTN_K,
        "attention.wv":    gguf.MODEL_TENSOR.V_ENC_ATTN_V,
        "attention.wo":    gguf.MODEL_TENSOR.V_ENC_ATTN_O,
        "attention_norm":  gguf.MODEL_TENSOR.V_ENC_INPUT_NORM,
        "ffn_norm":        gguf.MODEL_TENSOR.V_ENC_POST_ATTN_NORM,
        "feed_forward.w1": gguf.MODEL_TENSOR.V_ENC_FFN_UP,
        "feed_forward.w2": gguf.MODEL_TENSOR.V_ENC_FFN_DOWN,
    }
    _POOL = {
        "wq": gguf.MODEL_TENSOR.V_MM_POOL_Q,
        "wk": gguf.MODEL_TENSOR.V_MM_POOL_K,
        "wv": gguf.MODEL_TENSOR.V_MM_POOL_V,
        "wo": gguf.MODEL_TENSOR.V_MM_POOL_O,
    }

    def get_vision_config(self) -> dict[str, Any]:
        config = dict(self.global_config["vit_config"])
        size = config["image_default_input_size"]
        assert size[0] == size[1]
        config["image_size"] = size[0]
        config["patch_size"] = config["image_patch_size"]
        # the layers after the last tapped one are not used
        n_layer = config["num_hidden_layers"]
        self.feature_layers = [il % n_layer for il in self.global_config["adapter_config"]["vit_layers"]]
        config["num_hidden_layers"] = max(self.feature_layers) + 1
        return config

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.MOLMO2)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams_vision["layer_norm_eps"])
        self.gguf_writer.add_vision_use_gelu(True)
        self.write_preprocessor()
        self.gguf_writer.add_vision_feature_layers(self.feature_layers)

    def write_preprocessor(self):
        pre = self.preprocessor_config
        pool, overlap = pre["pooling_size"], pre["overlap_margins"]
        assert pool[0] == pool[1] and overlap[0] == overlap[1]
        assert pre["image_use_col_tokens"] and not pre["use_single_crop_col_tokens"] and pre["use_single_crop_start_token"]
        self.gguf_writer.add_vision_projector_scale_factor(pool[0])
        self.gguf_writer.add_vision_preproc_max_tiles(pre["max_crops"])
        self.gguf_writer.add_vision_preproc_overlap_patches(overlap[0])

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if "patch_embd" in new_name or "position" in new_name or "token_embd" in new_name:
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        if not name.startswith("model.vision_backbone.") and name != "model.transformer.wte.new_embedding":
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        assert self.hparams_vision is not None
        T = gguf.MODEL_TENSOR
        if name == "model.transformer.wte.new_embedding":
            first = self.global_config["text_config"]["vocab_size"]
            def rows(*keys: str) -> Tensor:
                return data_torch[torch.tensor([self.global_config[k] - first for k in keys])]
            # same order as mtmd_molmo2_layout::token
            yield self.format_tensor_name(T.V_MM_TOK_EMBD), rows(
                "image_col_id", "image_start_token_id", "low_res_image_start_token_id", "image_end_token_id")
            # added to every image embedding
            yield self.format_tensor_name(T.V_MMPROJ, 2, ".bias"), rows("image_patch_id").squeeze(0)
            return
        if name == self._VIT + "positional_embedding":
            yield self.format_tensor_name(T.V_ENC_EMBD_POS), data_torch
            return
        base, suffix = name.rsplit(".", 1)
        suffix = "." + suffix
        if base == self._VIT + "patch_embedding":
            if suffix == ".weight":
                # linear layer over (y, x, channel) -> conv
                p = self.hparams_vision["patch_size"]
                data_torch = data_torch.reshape(-1, p, p, 3).permute(0, 3, 1, 2)
            yield self.format_tensor_name(T.V_ENC_EMBD_PATCH, suffix=suffix), data_torch
        elif base.startswith(self._VIT + "transformer.resblocks."):
            il, part = base.removeprefix(self._VIT + "transformer.resblocks.").split(".", 1)
            if int(il) < self.hparams_vision["num_hidden_layers"]:
                yield self.format_tensor_name(self._BLOCKS[part], int(il), suffix), data_torch
        elif base.startswith("model.vision_backbone.image_pooling_2d."):
            yield self.format_tensor_name(self._POOL[base.rsplit(".", 1)[1]], suffix=suffix), data_torch
        else:
            # w1 = gate, w2 = down, w3 = up
            idx = int(base.removeprefix("model.vision_backbone.image_projector.w"))
            yield self.format_tensor_name(T.V_MMPROJ, idx, suffix), data_torch


@ModelBase.register("Molmo3ForConditionalGeneration")
@ModelBase.example("allenai/Molmo3-8B", "allenai/Molmo3-4B")
class Molmo3Model(Qwen3Model):
    """Qwen3, without the heads that point at pixels: the model answers in text"""
    model_arch = gguf.MODEL_ARCH.QWEN3

    _RENAMES = {
        "attn_norm": "input_layernorm",
        "ff_norm":   "post_attention_layernorm",
        "ff_out":    "mlp.down_proj",
        "attn_out":  "self_attn.o_proj",
        "q_norm":    "self_attn.q_norm",
        "k_norm":    "self_attn.k_norm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hparams["qk_norm_type"] != "qwen3":
            raise NotImplementedError("Only the Molmo3 models built on Qwen3 are supported")
        self._embd: dict[str, Tensor] = {}

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        if name != "lm_head.weight" and not name.startswith("model.transformer."):
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.startswith("model.transformer.wte."):
            # the additional tokens have their own table
            self._embd[name.rsplit(".", 1)[1]] = data_torch
            if len(self._embd) == 2:
                embd = torch.cat([self._embd["embedding"], self._embd["new_embedding"]], dim=0)
                yield from super().modify_tensors(embd, "model.embed_tokens.weight", bid)
        elif name == "model.transformer.ln_f.weight":
            yield from super().modify_tensors(data_torch, "model.norm.weight", bid)
        elif name.startswith("model.transformer.blocks."):
            assert bid is not None
            prefix = f"model.layers.{bid}."
            part = name.removeprefix(f"model.transformer.blocks.{bid}.").removesuffix(".weight")
            if part == "att_proj":
                n_head, n_kv, d_head = (self.hparams[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
                parts = data_torch.split([n_head * d_head, n_kv * d_head, n_kv * d_head], dim=0)
                for key, data in zip(("q_proj", "k_proj", "v_proj"), parts):
                    yield from super().modify_tensors(data, f"{prefix}self_attn.{key}.weight", bid)
            elif part == "ff_proj":
                up, gate = data_torch.chunk(2, dim=0)
                yield from super().modify_tensors(up, f"{prefix}mlp.up_proj.weight", bid)
                yield from super().modify_tensors(gate, f"{prefix}mlp.gate_proj.weight", bid)
            else:
                yield from super().modify_tensors(data_torch, f"{prefix}{self._RENAMES[part]}.weight", bid)
        else:
            yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("Molmo3ForConditionalGeneration")
@ModelBase.example("allenai/Molmo3-8B", "allenai/Molmo3-4B")
class Molmo3VisionModel(Molmo2VisionModel):
    _PREFIXES = {
        "model.vit.":                         "model.vision_backbone.image_vit.",
        "model.connector.image_pooling_2d.":  "model.vision_backbone.image_pooling_2d.",
        "model.connector.image_projector.":   "model.vision_backbone.image_projector.",
    }

    def get_vision_config(self) -> dict[str, Any]:
        config = dict(self.global_config["vision_config"])
        size = config["image_size"]
        assert size[0] == size[1]
        config["image_size"] = size[0]
        n_layer = config["num_hidden_layers"]
        self.feature_layers = [il % n_layer for il in self.global_config["adapter_config"]["vision_feature_layer"]]
        config["num_hidden_layers"] = max(self.feature_layers) + 1
        rope = (self.global_config.get("rope_parameters") or {}).get("patch_position") or {}
        if rope.get("rope_theta", 10000.0) != 10000.0 or rope.get("rope_type", "default") != "default":
            raise NotImplementedError("Only the default patch positions of Molmo3 are supported")
        return config

    def write_preprocessor(self):
        assert self.hparams_vision is not None
        pre = self.preprocessor_config
        pool, overlap = pre["pooling_size"], pre["overlap_margins"]
        assert pool[0] == pool[1] and overlap[0] == overlap[1]
        self.gguf_writer.add_vision_projector_scale_factor(pool[0])
        self.gguf_writer.add_vision_preproc_max_tiles(pre["max_crops"])
        self.gguf_writer.add_vision_preproc_overlap_patches(overlap[0])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("model.connector.positional_embeddings.") or name.startswith("model.subpatch_pos_embed."):
            return MmprojModel.filter_tensors(item)
        for old, new in cls._PREFIXES.items():
            if name.startswith(old):
                name = new + name.removeprefix(old)
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        if name == "model.transformer.wte.new_embedding":
            first = self.global_config["text_config"]["vocab_size"] - data_torch.shape[0]
            ids = [self.global_config[k] - first for k in (
                "image_col_id", "image_start_token_id", "low_res_image_start_token_id", "image_end_token_id")]
            # the image embeddings replace those of the image patch tokens
            yield self.format_tensor_name(T.V_MM_TOK_EMBD), data_torch[torch.tensor(ids)]
        elif name == "model.connector.positional_embeddings.bias":
            yield self.format_tensor_name(T.V_MM_POOL_POS), data_torch
        elif name.startswith("model.subpatch_pos_embed.proj."):
            yield self.format_tensor_name(T.V_MM_PATCH_POS, suffix="." + name.rsplit(".", 1)[1]), data_torch
        else:
            yield from super().modify_tensors(data_torch, name, bid)
