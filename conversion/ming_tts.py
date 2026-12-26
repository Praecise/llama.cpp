from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, MmprojModel, gguf, logger
from .qwen import Qwen2Model

# predefined voices of the checkpoint, the first one is the default
VOICES = ("US_Emma", "US_James", "UK_George", "UK_Charlotte")


def _load_config(dir_model: Path) -> dict[str, Any] | None:
    path = dir_model / "config.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if config.get("architectures") != ["BailingMMNativeForConditionalGeneration"] or "ditar_config" not in config:
        return None
    return config


@ModelBase.register_hparams_loader(lambda dir_model: _load_config(dir_model) is not None)
def _load_ming_tts_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Ming TTS checkpoint")
    config = _load_config(dir_model)
    assert config is not None
    if config.get("model_type") != "dense":
        raise NotImplementedError(f"Ming TTS: only the dense backbone is supported, not {config.get('model_type')}")
    dit, agg = config["ditar_config"], config["aggregator_config"]
    if dit["patch_size"] != 1 or dit.get("history_patch_size", 1) != 1:
        raise NotImplementedError("Ming TTS: only one latent per backbone row is supported")
    for key in ("hidden_size", "depth", "num_heads", "mlp_ratio"):
        if dit[key] != agg[key]:
            raise NotImplementedError(f"Ming TTS: the flow head and the aggregator differ in {key}")
    audio = {
        "hidden_size":         dit["hidden_size"],
        "intermediate_size":   int(dit["hidden_size"] * dit["mlp_ratio"]),
        "num_hidden_layers":   dit["depth"],
        "num_attention_heads": dit["num_heads"],
    }
    return {**config, "architectures": ["MingTTSModel"], "text_config": {**config["llm_config"], "architectures": ["MingTTSModel"]}, "audio_config": audio}


@ModelBase.register("MingTTSModel")
@ModelBase.example("inclusionAI/Ming-3.0-tts-0.5B")
class MingTTSTextModel(Qwen2Model):
    model_arch = gguf.MODEL_ARCH.QWEN2

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # the backbone is a plain Qwen2, the rest goes to the mmproj
        if not name.startswith("model."):
            return None
        return super().filter_tensors((name.removeprefix("model."), gen))


@ModelBase.register("MingTTSModel")
@ModelBase.example("inclusionAI/Ming-3.0-tts-0.5B")
class MingTTSMmprojModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = True

    # DiT blocks of the flow head and of the aggregator
    _DIT_MAP = {
        "norm1":         "ln1",
        "attn.to_q":     "attn_q",
        "attn.to_k":     "attn_k",
        "attn.to_v":     "attn_v",
        "attn.to_out.0": "attn_out",
        "norm2":         "ln2",
        "mlp.ff.0.0":    "ffn_up",
        "mlp.ff.2":      "ffn_down",
    }

    # Qwen2 layers of the audio decoder
    _DEC_MAP = {
        "input_layernorm":          "ln1",
        "self_attn.q_proj":         "attn_q",
        "self_attn.k_proj":         "attn_k",
        "self_attn.v_proj":         "attn_v",
        "self_attn.o_proj":         "attn_out",
        "post_attention_layernorm": "ln2",
        "mlp.gate_proj":            "ffn_gate",
        "mlp.up_proj":              "ffn_up",
        "mlp.down_proj":            "ffn_down",
    }

    _BLOCKS = {
        "flowloss.cfm.model.blocks.":    ("a.gen.code", _DIT_MAP),
        "linear_proj_audio.blocks.":     ("a.gen.agg",  _DIT_MAP),
        "audio.decoder.decoder.layers.": ("a.gen.dec",  _DEC_MAP),
    }

    _PROJ_MAP = {
        "flowloss.cfm.model.t_embedder.time_mlp.0":            "a.gen.dit.time_mlp.0",
        "flowloss.cfm.model.t_embedder.time_mlp.2":            "a.gen.dit.time_mlp.1",
        "flowloss.cfm.model.x_embedder":                       "a.gen.dit.in_proj",
        "flowloss.cfm.model.c_embedder.cond_embedder":         "a.gen.dit.cond_proj",
        "flowloss.cfm.model.final_layer.norm_final":           "a.gen.dit.post_ln",
        "flowloss.cfm.model.final_layer.linear":               "a.gen.dit.out_proj",
        "linear_proj_audio.word_embedder":                     "a.gen.agg.cls",
        "linear_proj_audio.x_embedder":                        "a.gen.agg.in_proj",
        "linear_proj_audio.final_layer.norm_final":            "a.gen.agg.post_ln",
        "linear_proj_audio.final_layer.linear":                "a.gen.agg.out_proj",
        "stop_head":                                           "a.gen.stop_head",
        "audio.decoder.fc1":                                   "a.gen.dec.in_proj",
        "audio.decoder.decoder.norm":                          "a.gen.dec.post_ln",
        "audio.decoder.head.out":                              "a.gen.dec.out_proj",
    }

    # the reference clip encoder and the speaker projection have no use without voice cloning
    _SKIP = ("model.", "audio.encoder.", "spk_head.", "audio.decoder.head.istft.", "audio.decoder.decoder.embed_tokens.",
             "flowloss.cfm.model.rotary_embed.", "linear_proj_audio.rotary_embed.")

    def set_gguf_parameters(self):
        audio = self.global_config["audio_config"]
        vae   = self.global_config["audio_tokenizer_config"]
        dec   = vae["dec_kwargs"]
        if vae["patch_size"] != 4 or dec["latent_dim"] != 64 or not dec["backbone"]["use_sliding_window"] or dec["backbone"]["sliding_window"] != 64:
            raise NotImplementedError("Ming TTS: unexpected audio decoder layout")
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_clip_has_gen_audio_encoder(True)
        self.gguf_writer.add_clip_gen_audio_projector_type(gguf.VisionProjectorType.MING_TTS_GEN)
        self.gguf_writer.add_gen_audio_projection_dim(self.n_embd_text)
        self.gguf_writer.add_gen_audio_embedding_length(audio["hidden_size"])
        self.gguf_writer.add_gen_audio_feed_forward_length(audio["intermediate_size"])
        self.gguf_writer.add_gen_audio_block_count(audio["num_hidden_layers"])
        self.gguf_writer.add_gen_audio_head_count(audio["num_attention_heads"])
        self.gguf_writer.add_gen_audio_attention_layernorm_eps(1e-6)
        self.gguf_writer.add_gen_audio_default_voice(VOICES[0])
        # the ODE solver and the decoder layout are hard-coded in tools/mtmd

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # captions and 1D tensors stay F32
        if new_name.startswith("voice.") or n_dims < 2:
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        return None if item[0].startswith(cls._SKIP) else item

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # already named by generate_extra_tensors()
        if name.startswith("voice."):
            yield (name, data_torch)
            return
        base, _, suffix = name.rpartition(".")
        for src, (dst, layer_map) in self._BLOCKS.items():
            if name.startswith(src):
                il, _, key = base.removeprefix(src).partition(".")
                yield (f"{dst}.blk.{il}.{layer_map[key]}.{suffix}", data_torch)
                return
        if base == "linear_proj_audio.word_embedder":
            data_torch = data_torch.reshape(-1)
        yield (f"{self._PROJ_MAP[base]}.{suffix}", data_torch)

    # a voice is the caption the checkpoint was trained on, see build_structured_instruction() in tts_tasks.py: stored as token ids
    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.dir_model)
        for voice in VOICES:
            item = {key: None for key in ("序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感")}
            item["序号"], item["说话人"] = 1, "speaker_1"
            item["BGM"] = {key: None for key in ("Genre", "Mood", "Instrument", "Theme", "ENV", "SNR")}
            item["IP"] = voice
            ids = tokenizer.encode(json.dumps({"audio_sequence": [item]}, ensure_ascii=False), add_special_tokens=False)
            yield (f"voice.{voice}", torch.tensor(ids, dtype=torch.float32))
