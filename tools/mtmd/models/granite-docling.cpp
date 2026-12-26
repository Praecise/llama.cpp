#include "models.h"

// Granite Docling v2: SigLIP, a pixel shuffle connector and one deepstack merger per tapped layer
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/granite_docling/modular_granite_docling.py
ggml_cgraph * mtmd_graph_granite_docling::build() {
    constexpr float eps_conn = 1e-5f; // default nn.LayerNorm

    const int scale_factor = hparams.n_merge;

    ggml_tensor * deepstack = nullptr;

    build_vit_opts opts;
    opts.callback_layer_end = [&](ggml_tensor * cur, int il) {
        const auto & layer = model.layers[il];
        if (!layer.has_deepstack()) {
            return;
        }
        ggml_tensor * feat = build_patch_merge_permute(cur, scale_factor);
        feat = build_norm(feat, layer.deepstack_norm_w, layer.deepstack_norm_b, NORM_TYPE_NORMAL, eps_conn, il);
        feat = build_ffn(feat,
            layer.deepstack_fc1_w, layer.deepstack_fc1_b,
            nullptr, nullptr,
            layer.deepstack_fc2_w, layer.deepstack_fc2_b,
            FFN_GELU_ERF, il);
        cb(feat, "deepstack_feat", il);
        deepstack = deepstack ? ggml_concat(ctx0, deepstack, feat, 0) : feat;
    };

    ggml_tensor * cur = build_vit(
        build_inp(), n_patches,
        NORM_TYPE_NORMAL,
        hparams.ffn_op,
        model.position_embeddings,
        nullptr, opts);

    cur = build_norm(cur, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, eps_conn, -1);
    cur = build_patch_merge_permute(cur, scale_factor);
    cur = build_mm(model.mm_fc_w, cur);
    cur = ggml_add(ctx0, cur, model.mm_pos_embd);

    cur = build_norm(cur, model.mm_norm_mid_w, model.mm_norm_mid_b, NORM_TYPE_NORMAL, eps_conn, -1);
    cur = ggml_gelu_erf(ctx0, cur);
    cur = build_mm(model.mm_2_w, cur);
    cur = build_norm(cur, model.mm_post_norm_w, model.mm_post_norm_b, NORM_TYPE_NORMAL, eps_conn, -1);

    // the text model splits the main embedding and the deepstack features again
    if (deepstack) {
        cur = ggml_concat(ctx0, cur, deepstack, 0);
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}
