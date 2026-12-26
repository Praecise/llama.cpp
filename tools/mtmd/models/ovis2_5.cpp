#include "models.h"

// Ovis 2.5 and 2.6: SigLIP2 with 2D rope, every merged patch is a distribution over a visual vocabulary and its
// embedding is the mean of that vocabulary's embeddings
// ref: https://huggingface.co/AIDC-AI/Ovis2.5-9B/blob/main/modeling_ovis2_5.py
ggml_cgraph * mtmd_graph_ovis2_5::build() {
    const int n_merge = hparams.n_merge;
    GGML_ASSERT(n_patches_x % n_merge == 0 && n_patches_y % n_merge == 0);

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // (n_embd, x, y) -> the patches of one output token are next to each other
    auto group_patches = [&](ggml_tensor * cur) {
        cur = ggml_reshape_4d(ctx0, cur, n_embd * n_merge, n_patches_x / n_merge, n_merge, n_patches_y / n_merge);
        cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
        return ggml_cont_2d(ctx0, cur, n_embd, n_patches);
    };

    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, build_inp_raw(), patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 1, 2, 0, 3)); // (x, y, n_embd) -> (n_embd, x, y)
    inp = ggml_add(ctx0, group_patches(inp), model.patch_bias);

    ggml_tensor * pos_embd = group_patches(resize_position_embeddings(GGML_SCALE_MODE_BICUBIC));

    int mrope_sections[4] = { d_head/4, d_head/4, d_head/4, d_head/4 };
    auto add_pos = [&](ggml_tensor * cur, const mtmd_layer &) {
        return ggml_rope_multi(
                    ctx0, cur, positions, nullptr,
                    d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION,
                    32768, hparams.rope_theta, 1, 0, 1, 32, 1);
    };

    // the head takes the output of the last layer, before the post norm
    build_vit_opts opts;
    opts.skip_post_ln = true;
    ggml_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, pos_embd, add_pos, opts);

    cur = ggml_reshape_2d(ctx0, cur, n_embd * n_merge * n_merge, n_patches / (n_merge * n_merge));
    cur = build_mm(model.mm_fc_w, cur);
    cur = build_norm(cur, model.mm_post_norm_w, model.mm_post_norm_b, NORM_TYPE_NORMAL, 1e-5, -1);
    cur = ggml_soft_max(ctx0, cur);
    cb(cur, "visual_tokens", -1);

    cur = build_mm(model.mm_visual_embd, cur);

    // start embedding, image, end embedding
    ggml_tensor * tok = ggml_cast(ctx0, model.mm_tok_embd, GGML_TYPE_F32);
    ggml_tensor * beg = ggml_view_2d(ctx0, tok, tok->ne[0], 1, tok->nb[1], 0);
    ggml_tensor * end = ggml_view_2d(ctx0, tok, tok->ne[0], 1, tok->nb[1], tok->nb[1]);
    cur = ggml_concat(ctx0, ggml_concat(ctx0, beg, cur, 1), end, 1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
