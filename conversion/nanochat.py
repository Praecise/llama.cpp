from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf


@ModelBase.register("NanoChatForCausalLM")
@ModelBase.example("nanochat-students/nanochat-d20")
class NanoChatModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NANOCHAT

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        if self.hparams["hidden_act"] != "relu2":
            raise ValueError(f"unsupported hidden_act {self.hparams['hidden_act']}")
        self.gguf_writer.add_final_logit_softcapping(self.hparams.get("logits_soft_cap") or self.hparams["final_logit_softcapping"])

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        yield from super().generate_extra_tensors()
        # the norms have no learned scale
        n_embd = self.hparams["hidden_size"]
        n_embd_head = self.hparams.get("head_dim") or n_embd // self.hparams["num_attention_heads"]
        yield self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD_NORM), torch.ones(n_embd)
        yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT_NORM), torch.ones(n_embd)
        for il in range(self.block_count):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_NORM, il), torch.ones(n_embd)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_NORM, il), torch.ones(n_embd)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q_NORM, il), torch.ones(n_embd_head)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K_NORM, il), torch.ones(n_embd_head)
