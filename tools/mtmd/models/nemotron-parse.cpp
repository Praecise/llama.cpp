#include "models.h"

// Nemotron Parse: C-RADIOv2-H and a neck that merges 4 patches of a row, the summary tokens come last
// ref: https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0/blob/main/hf_nemotron_parse_modeling.py
ggml_cgraph * mtmd_graph_nemotron_parse::build() {
    const int n_merge     = hparams.n_merge;
    const int n_registers = model.class_embedding->ne[1];
    const int n_side      = (int) std::sqrt(model.position_embeddings->ne[1]);
    const int n_summary   = model.mm_4_w->ne[0] / n_embd; // the converter puts the summary tokens first
    GGML_ASSERT(n_patches_x <= n_side && n_patches_y <= n_side && n_patches_x % n_merge == 0);
    GGML_ASSERT(n_summary <= n_registers);

    // the page takes the top left part of the position table
    ggml_tensor * pos = model.position_embeddings;
    pos = ggml_view_3d(ctx0, pos, n_embd, n_patches_x, n_patches_y, pos->nb[1], pos->nb[1] * n_side, 0);
    pos = ggml_cont_2d(ctx0, pos, n_embd, n_patches);

    ggml_tensor * inp = ggml_add(ctx0, build_inp(), pos);
    inp = ggml_concat(ctx0, model.class_embedding, inp, 1);

    ggml_tensor * cur = build_vit(inp, n_registers + n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, nullptr);

    ggml_tensor * summary = ggml_view_2d(ctx0, cur, n_embd, n_summary, cur->nb[1], 0);
    summary = ggml_cont_2d(ctx0, summary, n_embd * n_summary, 1);
    summary = ggml_add(ctx0, build_mm(model.mm_4_w, summary), model.mm_4_b);
    summary = build_norm(summary, model.mm_5_w, model.mm_5_b, NORM_TYPE_NORMAL, 1e-6, -1);
    cb(summary, "summary", -1);

    cur = ggml_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], n_registers * cur->nb[1]);
    cur = ggml_add(ctx0, build_mm(model.mm_0_w, cur), model.mm_0_b);
    cur = build_norm(cur, model.mm_1_w, model.mm_1_b, NORM_TYPE_NORMAL, 1e-6, -1);

    // conv with a (1, n_merge) kernel and stride
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * n_merge, n_patches / n_merge);
    cur = build_mm(model.mm_2_w, cur);
    cur = build_norm(cur, model.mm_3_w, model.mm_3_b, NORM_TYPE_NORMAL, 1e-6, -1);
    cb(cur, "neck_out", -1);

    cur = ggml_concat(ctx0, cur, summary, 1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
