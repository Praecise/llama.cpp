#include "models.h"

// LLaVA-OneVision 1.5: ViT with 2D rope, a class embedding with learned rope angles and the Qwen2-VL merger
// ref: https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct/blob/main/modeling_llavaonevision1_5.py
ggml_cgraph * mtmd_graph_llava_ov15::build() {
    GGML_ASSERT(hparams.n_merge == 2);
    GGML_ASSERT(n_patches_x % 2 == 0 && n_patches_y % 2 == 0);
    GGML_ASSERT(model.class_embedding && ggml_nelements(model.class_rope) == d_head/2);

    const int n_pos = n_patches + 1;

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // the two halves of a head rotate by the same angles
    ggml_tensor * angles  = ggml_reshape_3d(ctx0, ggml_cast(ctx0, model.class_rope, GGML_TYPE_F32), d_head/2, 1, 1);
    ggml_tensor * cls_cos = ggml_cos(ctx0, angles);
    ggml_tensor * cls_sin = ggml_sin(ctx0, angles);

    int mrope_sections[4] = { d_head/4, d_head/4, d_head/4, d_head/4 };
    auto add_pos = [&](ggml_tensor * cur, const mtmd_layer &) {
        ggml_tensor * a = ggml_view_3d(ctx0, cur, d_head/2, n_head, 1, cur->nb[1], cur->nb[2], 0);
        ggml_tensor * b = ggml_view_3d(ctx0, cur, d_head/2, n_head, 1, cur->nb[1], cur->nb[2], ggml_row_size(cur->type, d_head/2));
        ggml_tensor * cls = ggml_concat(ctx0,
                ggml_sub(ctx0, ggml_mul(ctx0, a, cls_cos), ggml_mul(ctx0, b, cls_sin)),
                ggml_add(ctx0, ggml_mul(ctx0, b, cls_cos), ggml_mul(ctx0, a, cls_sin)), 0);

        ggml_tensor * patches = ggml_view_3d(ctx0, cur, d_head, n_head, n_patches, cur->nb[1], cur->nb[2], cur->nb[2]);
        patches = ggml_rope_multi(ctx0, patches, positions, nullptr,
                d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);

        return ggml_concat(ctx0, cls, patches, 2);
    };

    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, build_inp_raw(), patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 1, 2, 0, 3)); // (x, y, n_embd) -> (n_embd, x, y)

    // reorder into 2x2 blocks
    inp = ggml_reshape_4d(ctx0, inp, n_embd * 2, n_patches_x / 2, 2, n_patches_y / 2);
    inp = ggml_permute(ctx0, inp, 0, 2, 1, 3);
    inp = ggml_cont_2d(ctx0, inp, n_embd, n_patches);

    ggml_tensor * cls = ggml_reshape_2d(ctx0, ggml_cast(ctx0, model.class_embedding, inp->type), n_embd, 1);
    inp = ggml_concat(ctx0, cls, inp, 1);

    // the class embedding is only used inside the ViT
    build_vit_opts opts;
    opts.skip_post_ln = true;
    ggml_tensor * cur = build_vit(ggml_reshape_3d(ctx0, inp, n_embd, n_pos, 1), n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos, opts);
    cur = ggml_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], cur->nb[1]);
    cur = build_norm(cur, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);

    cur = ggml_reshape_2d(ctx0, cur, n_embd * 4, n_patches / 4);
    cur = build_ffn(cur, model.mm_0_w, model.mm_0_b, nullptr, nullptr, model.mm_1_w, model.mm_1_b, FFN_GELU_ERF, -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
