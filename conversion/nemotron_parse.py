from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, MmprojModel, ModelBase, TextModel, gguf


# the user turn holds the media marker, and may hold its own control tokens after a <s>
_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'user' -%}"
    "{{- message['content'] -}}"
    "{%- if '<s>' not in message['content'] -%}{{- '__TASK__' -}}{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def _is_nemotron_parse_checkpoint(dir_model: Path) -> bool:
    if not (dir_model / "config.json").is_file():
        return False
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config.get("model_type") == "nemotron_parse"


# the decoder is the text model, its width is the mmproj output width
@ModelBase.register_hparams_loader(_is_nemotron_parse_checkpoint)
def _load_nemotron_parse_hparams(dir_model: Path) -> dict[str, Any]:
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    dec = config["decoder"]
    assert dec["scale_embedding"] and dec["activation_function"] == "gelu"
    config["text_config"] = {
        "hidden_size": dec["d_model"],
        "intermediate_size": dec["decoder_ffn_dim"],
        "num_attention_heads": dec["decoder_attention_heads"],
        "num_hidden_layers": dec["decoder_layers"],
        "max_position_embeddings": config["max_sequence_length"],
        "vocab_size": dec["vocab_size"],
        "layer_norm_eps": 1e-5,
    }
    return config


@ModelBase.register("NemotronParseForConditionalGeneration")
@ModelBase.example("nvidia/NVIDIA-Nemotron-Parse-2.0", "nvidia/NVIDIA-Nemotron-Parse-v1.1")
class NemotronParseModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOTRON_PARSE

    _LAYER = {
        "self_attn_layer_norm":    gguf.MODEL_TENSOR.ATTN_NORM,
        "self_attn.q_proj":        gguf.MODEL_TENSOR.ATTN_Q,
        "self_attn.k_proj":        gguf.MODEL_TENSOR.ATTN_K,
        "self_attn.v_proj":        gguf.MODEL_TENSOR.ATTN_V,
        "self_attn.out_proj":      gguf.MODEL_TENSOR.ATTN_OUT,
        "encoder_attn_layer_norm": gguf.MODEL_TENSOR.DEC_CROSS_ATTN_NORM,
        "encoder_attn.q_proj":     gguf.MODEL_TENSOR.DEC_CROSS_ATTN_Q,
        "encoder_attn.k_proj":     gguf.MODEL_TENSOR.DEC_CROSS_ATTN_K,
        "encoder_attn.v_proj":     gguf.MODEL_TENSOR.DEC_CROSS_ATTN_V,
        "encoder_attn.out_proj":   gguf.MODEL_TENSOR.DEC_CROSS_ATTN_OUT,
        "final_layer_norm":        gguf.MODEL_TENSOR.FFN_NORM,
        "fc1":                     gguf.MODEL_TENSOR.FFN_UP,
        "fc2":                     gguf.MODEL_TENSOR.FFN_DOWN,
    }
    _TOP = {
        "decoder.embed_tokens":        gguf.MODEL_TENSOR.TOKEN_EMBD,
        "decoder.layernorm_embedding": gguf.MODEL_TENSOR.TOKEN_EMBD_NORM,
        "decoder.layer_norm":          gguf.MODEL_TENSOR.OUTPUT_NORM,
        "lm_head":                     gguf.MODEL_TENSOR.OUTPUT,
    }

    def get_vocab_base_pre(self, tokenizer) -> str:
        # the prompt is made of control tokens only, the text splitting rules never apply
        return "gpt-2"

    def set_vocab(self):
        tokens, toktypes, tokpre = self.get_vocab_base()
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)
        # the prompt starts with the decoder start token
        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_add_eos_token(False)
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True, n_vocab=len(tokens))
        task = "<s><predict_bbox><predict_classes><output_markdown>"
        if "<predict_no_text_in_pic>" in tokens:
            task += "<predict_no_text_in_pic>"
        special_vocab.chat_template = _CHAT_TEMPLATE.replace("__TASK__", task)
        special_vocab.add_special_token = {}
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_decoder_start_token_id(self.hparams["decoder_start_token_id"])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        # the extra heads are for training
        if name.startswith(("encoder.", "decoder.extra_")):
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        base, suffix = name.rsplit(".", 1)
        suffix = "." + suffix
        if base == "decoder.embed_positions":
            # the first 2 rows are not used
            n_ctx = self.hparams["max_position_embeddings"]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.POS_EMBD), data_torch[2:2 + n_ctx]
        elif bid is not None:
            part = base.removeprefix(f"decoder.layers.{bid}.")
            yield self.format_tensor_name(self._LAYER[part], bid, suffix), data_torch
        elif base == "lm_head" and self.hparams.get("tie_word_embeddings"):
            return
        else:
            yield self.format_tensor_name(self._TOP[base], suffix=suffix), data_torch


@ModelBase.register("NemotronParseForConditionalGeneration")
@ModelBase.example("nvidia/NVIDIA-Nemotron-Parse-2.0", "nvidia/NVIDIA-Nemotron-Parse-v1.1")
class NemotronParseVisionModel(MmprojModel):
    _RADIO = "encoder.model_encoder.radio_model."
    _NECK = {
        "encoder.conv1":       0,
        "encoder.layer_norm1": 1,
        "encoder.conv2":       2,
        "encoder.layer_norm2": 3,
        "encoder.sum_proj":    4,
        "encoder.layer_norm3": 5,
    }

    def get_vision_config(self) -> dict[str, Any]:
        encoder = self.global_config["encoder"]
        if encoder["version"] != "radio_v2.5-h":
            raise NotImplementedError(f"Unsupported image encoder {encoder['version']}")
        # the config does not have the ViT-H sizes
        return {
            "hidden_size": 1280,
            "intermediate_size": 5120,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "patch_size": encoder["patch_size"],
            "image_size": self.global_config["image_size"][0],
        }

    def set_gguf_parameters(self):
        # some versions normalize in the model and not in the processor
        self.preprocessor_config["image_mean"] = [0.48145466, 0.4578275, 0.40821073]
        self.preprocessor_config["image_std"] = [0.26862954, 0.26130258, 0.27577711]
        super().set_gguf_parameters()
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.NEMOTRON_PARSE)
        self.gguf_writer.add_vision_attention_layernorm_eps(1e-6)
        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_preproc_image_width(self.global_config["image_size"][1])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        if not name.startswith("encoder.") or ".input_conditioner." in name:
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        base, suffix = name.rsplit(".", 1)
        if base in self._NECK:
            if base == "encoder.conv1":
                data_torch = data_torch.squeeze(-1) if suffix == "weight" else data_torch
            elif base == "encoder.conv2":
                # (out, in, 1, 4) -> linear layer over 4 patches
                data_torch = data_torch.squeeze(2).permute(0, 2, 1).flatten(1)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_MMPROJ, self._NECK[base], "." + suffix), data_torch
            return

        assert name.startswith(self._RADIO), name
        if name.endswith(".summary_idxs"):
            return
        name = name.replace(self._RADIO, "vision_model.radio_model.")
        if name.endswith("cls_token.token"):
            # the tokens have no position, so the summary ones can go first
            idxs = LazyTorchTensor.to_eager(self.model_tensors[self._RADIO + "summary_idxs"]()).tolist()
            data_torch = data_torch[idxs + [i for i in range(data_torch.shape[0]) if i not in idxs]]
        elif name.endswith("patch_generator.pos_embed"):
            name += ".weight"
            data_torch = data_torch.squeeze(0)
        elif "patch_generator.embedder" in name:
            p = self.hparams["patch_size"]
            data_torch = data_torch.reshape(-1, 3, p, p)
        yield from super().modify_tensors(data_torch, name, bid)
