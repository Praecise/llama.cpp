from __future__ import annotations

from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf


@ModelBase.register("Ovis2_5", "Ovis2_6ForCausalLM", "Ovis2_6_MoeForCausalLM")
@ModelBase.example("AIDC-AI/Ovis2.5-9B", "AIDC-AI/Ovis2.5-2B", "AIDC-AI/Ovis2.6-30B-A3B")
class Ovis2_5VisionModel(MmprojModel):
    def get_vision_config(self) -> dict[str, Any]:
        config = self.global_config["vit_config"]
        if config["fullatt_block_indexes"] is not None or not config["use_rope"] or not config["preserve_original_pe"] \
                or config["temporal_patch_size"] != 1:
            raise NotImplementedError("Unsupported Ovis vision settings")
        return config

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        assert self.hparams_vision["hidden_act"] == "gelu_pytorch_tanh"
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.OVIS2_5)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams_vision["layer_norm_eps"])
        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_spatial_merge_size(self.hparams_vision["hidden_stride"])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        if not name.startswith(("visual_tokenizer.", "vte.")):
            return None
        # the head takes the output of the last layer
        if ".post_layernorm." in name:
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        if name == "vte.weight":
            # the last 4 are the image start, image end, video start and video end
            yield self.format_tensor_name(T.V_MM_VISUAL_EMBD), data_torch[:-4].transpose(0, 1).contiguous()
            yield self.format_tensor_name(T.V_MM_TOK_EMBD), data_torch[-4:]
        elif name == "visual_tokenizer.head.0.weight":
            yield self.format_tensor_name(T.V_MMPROJ_FC), data_torch
        elif name.startswith("visual_tokenizer.head.1."):
            yield self.format_tensor_name(T.V_MM_POST_NORM, suffix="." + name.rsplit(".", 1)[1]), data_torch
        else:
            name = name.replace("visual_tokenizer.vit.vision_model.", "vision_tower.vision_model.")
            yield from super().modify_tensors(data_torch, name, bid)
