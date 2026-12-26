from __future__ import annotations

from typing import Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf


@ModelBase.register("LLaVAOneVision1_5_ForConditionalGeneration")
@ModelBase.example("lmms-lab/LLaVA-OneVision-1.5-4B-Instruct", "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct")
class LlavaOneVision15VisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.hparams_vision is not None
        self.hparams_vision["num_attention_heads"] = self.hparams_vision["num_heads"]
        self.hparams_vision["num_hidden_layers"] = self.hparams_vision["depth"]
        self.hparams_vision["image_size"] = self.hparams_vision.get("image_size", 560)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        if self.hparams_vision["hidden_act"] != "gelu":
            raise ValueError(f"unsupported hidden_act {self.hparams_vision['hidden_act']}")
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.LLAVA_OV15)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams_vision["layer_norm_eps"])
        self.gguf_writer.add_vision_spatial_merge_size(self.hparams_vision["spatial_merge_size"])
        self.gguf_writer.add_vision_min_pixels(int(self.preprocessor_config["min_pixels"]))
        self.gguf_writer.add_vision_max_pixels(int(self.preprocessor_config["max_pixels"]))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        name = name.removeprefix("model.")
        if not name.startswith("visual."):
            return None
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "visual.class_pos_emb":
            yield "v.class_rope", data_torch.flatten()
            return
        if name.startswith("visual.merger.mlp."):
            yield name.replace("visual.merger.mlp.", "mm."), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if new_name in ("v.class_rope", "v.class_embd"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
