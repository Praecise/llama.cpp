#include "models.h"

// ERNIE 4.5 VL: ViT with 2D rope and a resampler that merges 2x2 patches and 2 frames
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/ernie4_5_vl_moe
ggml_cgraph * mtmd_graph_ernie45vl::build() {
    GGML_ASSERT(hparams.n_merge == 2);
    GGML_ASSERT(n_patches_x % 2 == 0 && n_patches_y % 2 == 0);

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    int mrope_sections[4] = { d_head/4, d_head/4, d_head/4, d_head/4 };
    auto add_pos = [&](ggml_tensor * cur, const mtmd_layer &) {
        return ggml_rope_multi(ctx0, cur, positions, nullptr,
                d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
    };

    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, build_inp_raw(), patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 1, 2, 0, 3)); // (x, y, n_embd) -> (n_embd, x, y)

    // reorder into 2x2 blocks
    inp = ggml_reshape_4d(ctx0, inp, n_embd * 2, n_patches_x / 2, 2, n_patches_y / 2);
    inp = ggml_permute(ctx0, inp, 0, 2, 1, 3);
    inp = ggml_cont_3d(ctx0, inp, n_embd, n_patches, 1);

    ggml_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);

    // spatial merge
    cur = ggml_reshape_2d(ctx0, cur, n_embd * 4, n_patches / 4);
    cur = build_ffn(cur, model.mm_0_w, model.mm_0_b, nullptr, nullptr, model.mm_1_w, model.mm_1_b, FFN_GELU_ERF, -1);
    cur = build_norm(cur, model.mm_2_w, model.mm_2_b, NORM_TYPE_NORMAL, eps, -1);
    cb(cur, "spatial_merge", -1);

    // temporal merge, an image is used as both frames
    cur = ggml_concat(ctx0, cur, cur, 0);
    cur = build_ffn(cur, model.mm_3_w, model.mm_3_b, nullptr, nullptr, model.mm_4_w, model.mm_4_b, FFN_GELU_ERF, -1);
    cur = build_norm(cur, model.mm_5_w, model.mm_5_b, NORM_TYPE_NORMAL, eps, -1);
    cb(cur, "temporal_merge", -1);

    cur = build_mm(model.mm_6_w, cur);
    cur = ggml_add(ctx0, cur, model.mm_6_b);
    cur = build_norm(cur, model.mm_post_norm_w, nullptr, NORM_TYPE_RMS, 1e-5, -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
