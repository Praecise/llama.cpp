#include "models.h"

// VideoLLaMA 3: SigLIP with 2D rope instead of learned positions and a 2-layer projector, images are not merged
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/video_llama_3
ggml_cgraph * mtmd_graph_videollama3::build() {
    GGML_ASSERT(hparams.n_merge == 1);

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    int mrope_sections[4] = { d_head/4, d_head/4, d_head/4, d_head/4 };
    auto add_pos = [&](ggml_tensor * cur, const mtmd_layer &) {
        return ggml_rope_multi(ctx0, cur, positions, nullptr,
                d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
    };

    ggml_tensor * cur = build_vit(build_inp(), n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);

    cur = build_ffn(cur, model.mm_0_w, model.mm_0_b, nullptr, nullptr, model.mm_1_w, model.mm_1_b, FFN_GELU_ERF, -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
