#include "models.h"
#include "llama-memory-recurrent.h"

void llama_model_olmo_hybrid::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,              hparams.ssm_d_inner); // value heads * value head size
    ml.get_key(LLM_KV_SSM_STATE_SIZE,              hparams.ssm_d_state); // key head size
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,          hparams.ssm_dt_rank); // value heads
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,             hparams.ssm_n_group); // key heads

    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_recr_impl[il] = (il + 1) % full_attn_interval != 0;
        }
    }

    GGML_ASSERT(hparams.ssm_d_conv > 1 && hparams.ssm_d_state > 0);
    GGML_ASSERT(hparams.ssm_dt_rank > 0 && hparams.ssm_dt_rank == hparams.ssm_n_group);
    GGML_ASSERT(hparams.ssm_d_inner % hparams.ssm_dt_rank == 0);

    switch (hparams.n_layer()) {
        case 32: type = LLM_TYPE_7B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_olmo_hybrid::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t hv        = hparams.ssm_dt_rank;
    const int64_t value_dim = hparams.ssm_d_inner;
    const int64_t key_dim   = int64_t(hparams.ssm_d_state) * hparams.ssm_n_group;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        if (hparams.is_recr(i)) {
            layer.attn_norm  = create_tensor(tn(LLM_TENSOR_ATTN_NORM,    "weight", i), {n_embd}, 0);
            layer.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, key_dim}, 0);
            layer.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, key_dim}, 0);
            layer.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, value_dim}, 0);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, value_dim}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {value_dim, n_embd}, 0);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, hv}, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, hv}, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i),           {hv}, 0);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {hv}, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {hparams.ssm_d_conv, 2 * key_dim + value_dim}, 0);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {value_dim / hv}, 0);
            layer.ffn_norm   = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        } else {
            create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_embd_head_k * n_head, n_embd}, 0);
            layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head_k * n_head}, 0);
            layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_k_gqa}, 0);
            layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);
            layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), {n_embd}, 0);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_olmo_hybrid::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_olmo_hybrid::graph::build_linear_layer(llm_graph_input_rs * inp, ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t hk = hparams.ssm_n_group;
    const int64_t sk = hparams.ssm_d_state;
    const int64_t sv = hparams.ssm_d_inner / hv;
    const int64_t kd = sk * hk;
    const int64_t vd = sv * hv;
    const int64_t cd = 2 * kd + vd;
    const int64_t nt = ubatch.n_seq_tokens;
    const int64_t ns = ubatch.n_seqs;

    ggml_tensor * mixed = ggml_concat(ctx0,
            ggml_concat(ctx0, build_lora_mm(layer.wq, cur), build_lora_mm(layer.wk, cur), 0), build_lora_mm(layer.wv, cur), 0);
    mixed = ggml_reshape_3d(ctx0, mixed, cd, nt, ns);

    ggml_tensor * conv = build_conv_state(inp, inp->mctx->get_r_l(il), mixed, hparams.ssm_d_conv, cd, il);
    conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, layer.ssm_conv1d));

    const auto section = [&](int64_t dim, int64_t heads, int64_t offset) {
        return ggml_cont(ctx0, ggml_view_4d(ctx0, conv, dim, heads, nt, ns,
                ggml_row_size(conv->type, dim), conv->nb[1], conv->nb[2], ggml_row_size(conv->type, offset)));
    };
    ggml_tensor * q = build_gdn_l2_norm(ctx0, section(sk, hk, 0),  1e-6f);
    ggml_tensor * k = build_gdn_l2_norm(ctx0, section(sk, hk, kd), 1e-6f);
    ggml_tensor * v = section(sv, hv, 2 * kd);

    // the file stores -exp(A_log)
    ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(layer.ssm_alpha, cur), layer.ssm_dt));
    g = ggml_reshape_4d(ctx0, ggml_mul(ctx0, g, layer.ssm_a), 1, hv, nt, ns);

    // beta in [0, 2] lets the update have negative eigenvalues
    ggml_tensor * b = ggml_scale(ctx0, ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, cur)), 2.0f);
    b = ggml_reshape_4d(ctx0, b, 1, hv, nt, ns);

    ggml_tensor * states_all = inp->mctx->get_s_l(il);
    ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp, states_all, hparams.n_embd_s(), ns), sk, sv, hv, ns);

    auto [out, new_state] = build_delta_net(q, k, v, g, b, state);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
            ggml_view_2d(ctx0, states_all, hparams.n_embd_s(), ns, states_all->nb[1],
                inp->mctx->get_head() * hparams.n_embd_s() * ggml_element_size(states_all))));

    out = ggml_cont_3d(ctx0, out, sv, hv, n_tokens);
    out = ggml_mul(ctx0, ggml_rms_norm(ctx0, out, 1e-5f), layer.ssm_norm);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, vd, n_tokens), ggml_silu(ctx0, build_lora_mm(layer.wqkv_gate, cur)));
    out = build_lora_mm(layer.wo, out);
    cb(out, "linear_attn_out", il);
    return out;
}

llama_model_olmo_hybrid::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    auto * inp = build_inp_mem_hybrid();

    // the released model has no rotary embedding
    ggml_tensor * inp_pos     = hparams.n_rot() > 0 ? build_inp_pos() : nullptr;
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        const auto & layer = model.layers[il];
        const bool linear = hparams.is_recr(il);
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = inpL;

        if (linear) {
            cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);
            cur = build_linear_layer(inp->get_recr(), cur, il);
        } else {
            ggml_tensor * q = build_norm(build_lora_mm(layer.wq, cur), layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * k = build_norm(build_lora_mm(layer.wk, cur), layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * v = build_lora_mm(layer.wv, cur);

            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head,    n_tokens);
            k = ggml_reshape_3d(ctx0, k, n_embd_head, n_head_kv, n_tokens);
            v = ggml_reshape_3d(ctx0, v, n_embd_head, n_head_kv, n_tokens);

            if (inp_pos) {
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
            }

            cur = build_attn(inp->get_attn(), layer.wo, nullptr,
                    q, k, v, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = linear ? build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il) : ffn_inp;
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        if (!linear) {
            cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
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
