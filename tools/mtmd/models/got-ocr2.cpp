#include "models.h"

// GOT-OCR 2: SAM encoder and its two stride-2 convolutions, then one linear layer
ggml_cgraph * mtmd_graph_got_ocr2::build() {
    ggml_tensor * cur = build_sam(build_inp_raw()); // [w, h, n_embd]

    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));

    cur = build_mm(model.mm_fc_w, cur);
    cur = ggml_add(ctx0, cur, model.mm_fc_b);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
