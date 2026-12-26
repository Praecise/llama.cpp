#include "models.h"

// LongCat Flash: a decoder layer holds two attention and two dense blocks, stored here as two layers.
// The experts read the input of the first dense block, their output is added after the second one.

// the norms inside the latent attention keep their own epsilon
static constexpr float LONGCAT_LATENT_NORM_EPS = 1e-6f;

void llama_model_longcat_flash::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_ZERO_COUNT,           hparams.n_expert_zero, false);

    if (hparams.n_layer() % 2 != 0) {
        throw std::runtime_error("longcat-flash needs an even number of layers");
    }
    if (hparams.n_expert == 0) {
        throw std::runtime_error("longcat-flash needs experts");
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_longcat_flash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_rope            = hparams.n_rot();
    const int64_t n_nope            = n_embd_head_k_mla - n_rope;
    const int64_t q_lora_rank       = hparams.n_lora_q;
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_ff_exp          = hparams.n_ff_exp();
    GGML_ASSERT(n_nope >= 1);

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);

        layer.wq_a      = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.wq_b      = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head_k_mla}, 0);
        layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, kv_lora_rank + n_rope}, 0);
        layer.wk_b      = create_tensor(tn(LLM_TENSOR_ATTN_K_B,      "weight", i), {n_nope, kv_lora_rank, n_head}, 0);
        layer.wv_b      = create_tensor(tn(LLM_TENSOR_ATTN_V_B,      "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,      "weight", i), {n_head * n_embd_head_v_mla, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);

        if (i % 2 == 0) {
            const int64_t n_route = n_expert + hparams.n_expert_zero;

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_route}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_route}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_longcat_flash::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_longcat_flash::graph::build_mla_layer(
        llm_graph_input_attn_k * inp, ggml_tensor * inp_pos, ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();
    const int64_t n_rope        = hparams.n_rot();
    const int64_t n_nope        = n_embd_head_k - n_rope;
    const int64_t kv_lora_rank  = hparams.n_lora_kv;

    // the converter puts the scales of the latents into the weights of these norms
    auto latent_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, LONGCAT_LATENT_NORM_EPS), w);
    };

    ggml_tensor * q = build_lora_mm(layer.wq_a, cur);
    q = latent_norm(q, layer.attn_q_a_norm);
    cb(q, "q_a_norm", il);
    q = build_lora_mm(layer.wq_b, q);
    cb(q, "q_b", il);

    const size_t q_head = ggml_row_size(q->type, n_embd_head_k);
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_nope, n_head, n_tokens, q_head, q_head * n_head, 0);
    ggml_tensor * q_pe   = ggml_view_3d(ctx0, q, n_rope, n_head, n_tokens, q_head, q_head * n_head, ggml_row_size(q->type, n_nope));

    ggml_tensor * kv_all = build_lora_mm(layer.wkv_a_mqa, cur);
    const size_t kv_row = ggml_row_size(kv_all->type, kv_lora_rank + n_rope);
    ggml_tensor * kv   = ggml_view_2d(ctx0, kv_all, kv_lora_rank, n_tokens, kv_row, 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_all, n_rope, 1, n_tokens, kv_row, kv_row, ggml_row_size(kv_all->type, kv_lora_rank));

    kv = latent_norm(kv, layer.attn_kv_a_norm);
    cb(kv, "kv_a_norm", il);

    q_pe = build_rope(q_pe, inp_pos, il);
    k_pe = build_rope(k_pe, inp_pos, il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    q_nope = build_lora_mm(layer.wk_b, q_nope);
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope, q_pe, 0);
    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, kv, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, Vcur, k_pe, 0);

    return build_attn(inp, layer.wo, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, 1.0f/sqrtf(float(n_embd_head_k)), il);
}

llama_model_longcat_flash::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params), model(model) {
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_k();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the output of the experts, from an even layer to the end of the next one
    ggml_tensor * shortcut = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * inpSA = inpL;

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_mla_layer(inp_attn, inp_pos, cur, il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            shortcut = ggml_get_rows(ctx0, shortcut, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (il % 2 == 0) {
            shortcut = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, false,
                    hparams.expert_weights_scale,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                    il);
            cb(shortcut, "ffn_moe_shortcut", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        if (il % 2 == 1) {
            cur = ggml_add(ctx0, cur, shortcut);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
