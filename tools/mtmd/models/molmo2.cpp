#include "models.h"

// Molmo2: SigLIP2 over the overview and the overlapping tiles, attention pooling of 2x2 patches over the whole
// picture, a SwiGLU projector, then the text embeddings of the tokens around the image
// Molmo3 adds the position of every patch and of every slot of a pooling window
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/molmo2/modular_molmo2.py
//      https://github.com/huggingface/transformers/blob/main/src/transformers/models/molmo3/modular_molmo3.py
ggml_cgraph * mtmd_graph_molmo2::build() {
    const int n_pos = tile_side * tile_side;
    const int px    = img.nx();

    // stacked tiles -> batch
    ggml_tensor * inp = build_inp_raw();
    inp = ggml_reshape_4d(ctx0, inp, px * px, n_tiles, 3, 1);
    inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 0, 2, 1, 3));
    inp = ggml_reshape_4d(ctx0, inp, px, px, 3, n_tiles);
    inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_reshape_3d(ctx0, inp, n_pos, n_embd, n_tiles);
    inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    inp = ggml_add(ctx0, inp, model.patch_bias);

    ggml_tensor * feats[2] = { nullptr, nullptr };

    build_vit_opts opts;
    opts.skip_post_ln = true;
    opts.callback_layer_end = [&](ggml_tensor * cur, int il) {
        for (int i = 0; i < 2; i++) {
            if (hparams.feature_layers[i] == il) {
                feats[i] = cur;
            }
        }
    };
    build_vit(inp, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, model.position_embeddings, nullptr, opts);
    GGML_ASSERT(feats[0] && feats[1]);

    ggml_tensor * cur = ggml_concat(ctx0, feats[0], feats[1], 0);
    const int64_t n_feat = cur->ne[0];
    cur = ggml_reshape_2d(ctx0, cur, n_feat, (int64_t) n_pos * n_tiles);

    // attention pooling, the query is the mean of the patches
    {
        const mtmd_molmo2_layout layout(tile_side, hparams.preproc_overlap_patches, hparams.n_merge, anyres.grid_x, anyres.grid_y);
        const int     n_pool = hparams.n_merge * hparams.n_merge;
        const int64_t n_img  = layout.pool.size() / n_pool;

        ggml_tensor * pool_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, layout.pool.size());
        ggml_set_name(pool_idx, "pool_idx");
        ggml_set_input(pool_idx);

        ggml_tensor * pool_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_pool, 1, 1, n_img);
        ggml_set_name(pool_mask, "pool_mask");
        ggml_set_input(pool_mask);
        if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
            pool_mask = ggml_cast(ctx0, pool_mask, GGML_TYPE_F16);
        }

        ggml_tensor * pool_mean = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_pool, n_img);
        ggml_set_name(pool_mean, "pool_mean");
        ggml_set_input(pool_mean);

        ggml_tensor * tok_order = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, layout.order.size());
        ggml_set_name(tok_order, "tok_order");
        ggml_set_input(tok_order);

        cur = ggml_get_rows(ctx0, cur, pool_idx);
        if (model.mm_patch_pos_w) {
            // sin and cos of the (view, row, column) of every pooled patch
            ggml_tensor * pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, model.mm_patch_pos_w->ne[0], layout.pool.size());
            ggml_set_name(pos, "patch_pos");
            ggml_set_input(pos);
            cur = ggml_add(ctx0, cur, ggml_add(ctx0, build_mm(model.mm_patch_pos_w, pos), model.mm_patch_pos_b));
        }
        cur = ggml_reshape_3d(ctx0, cur, n_feat, n_pool, n_img);

        ggml_tensor * query = ggml_mul(ctx0, cur, pool_mean);
        query = ggml_cont(ctx0, ggml_permute(ctx0, query, 1, 0, 2, 3));
        query = ggml_sum_rows(ctx0, query);
        query = ggml_reshape_2d(ctx0, query, n_feat, n_img);

        if (model.mm_pool_pos) {
            // the slot embeddings also enter the mean over the padding, which is over the valid patches only
            ggml_tensor * slot_pos = ggml_view_2d(ctx0, model.mm_pool_pos, n_feat, n_pool, model.mm_pool_pos->nb[1], 0);
            ggml_tensor * slot_sum = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, slot_pos)));
            slot_sum = ggml_reshape_2d(ctx0, slot_sum, n_feat, 1);

            ggml_tensor * pool_rcp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_img);
            ggml_set_name(pool_rcp, "pool_rcp");
            ggml_set_input(pool_rcp);

            query = ggml_add(ctx0, query, ggml_mul(ctx0, ggml_repeat_4d(ctx0, slot_sum, n_feat, n_img, 1, 1), pool_rcp));
            cur   = ggml_add(ctx0, cur, slot_pos);
        }

        ggml_tensor * q = ggml_add(ctx0, build_mm(model.mm_pool_q_w, query), model.mm_pool_q_b);
        ggml_tensor * k = ggml_add(ctx0, build_mm(model.mm_pool_k_w, cur),   model.mm_pool_k_b);
        ggml_tensor * v = ggml_add(ctx0, build_mm(model.mm_pool_v_w, cur),   model.mm_pool_v_b);
        q = ggml_reshape_4d(ctx0, q, d_head, n_head, 1,      n_img);
        k = ggml_reshape_4d(ctx0, k, d_head, n_head, n_pool, n_img);
        v = ggml_reshape_4d(ctx0, v, d_head, n_head, n_pool, n_img);
        cur = build_attn(model.mm_pool_o_w, model.mm_pool_o_b, q, k, v, pool_mask, kq_scale, -1);
        cb(cur, "pooled", -1);

        cur = build_ffn(cur,
            model.mm_3_w, nullptr,
            model.mm_1_w, nullptr,
            model.mm_2_w, model.mm_2_b, // molmo2: the bias is the text embedding of the image patch token
            FFN_SILU, -1);

        // weave in the tokens around the image
        cur = ggml_concat(ctx0, cur, ggml_cast(ctx0, model.mm_tok_embd, GGML_TYPE_F32), 1);
        cur = ggml_get_rows(ctx0, cur, tok_order);
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}
