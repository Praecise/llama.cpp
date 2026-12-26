from __future__ import annotations

from typing import Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf


@ModelBase.register("VideoLlama3ForConditionalGeneration")
@ModelBase.example("lkhl/VideoLLaMA3-2B-Image-HF")
class VideoLlama3VisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.hparams_vision is not None
        self.hparams_vision["image_size"] = self.hparams_vision.get("image_size", 560)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        if self.hparams_vision["hidden_act"] != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported hidden_act {self.hparams_vision['hidden_act']}")
        size = self.preprocessor_config["size"]
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.VIDEOLLAMA3)
        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams_vision["layer_norm_eps"])
        self.gguf_writer.add_vision_spatial_merge_size(1)  # only video frames are merged
        self.gguf_writer.add_vision_min_pixels(int(size["shortest_edge"]))
        self.gguf_writer.add_vision_max_pixels(int(size["longest_edge"]))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        if not item[0].startswith(("model.vision_model.", "model.projector.")):
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.startswith("model.projector.readout."):
            yield name.replace("model.projector.readout.", "mm."), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)
