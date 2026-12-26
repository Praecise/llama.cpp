#include "models.h"

#include <algorithm>

void llama_model_bailingmoe25::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       hparams.n_norm_groups);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,         hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,       hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,           hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,            hparams.n_lora_q, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,              hparams.n_expert_shared);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,        hparams.n_layer_dense_lead);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,             hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,              hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,               hparams.expert_gating_func);

    // head size of the linear layers, the full attention layers cache the compressed keys instead
    hparams.n_embd_head_la = hparams.n_embd_head_v_full;

    GGML_ASSERT(hparams.n_layer() > 1);
    GGML_ASSERT(hparams.n_norm_groups > 0 && (hparams.n_embd_head_la * hparams.n_head()) % hparams.n_norm_groups == 0);

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_bailingmoe25::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t d_inner          = hparams.n_embd_head_la * n_head;
    const int64_t kv_lora_rank     = hparams.n_lora_kv;
    const int64_t q_lora_rank      = hparams.n_lora_q;
    const int64_t qk_rope_head_dim = hparams.n_rot();
    const int64_t qk_head_dim      = hparams.n_embd_head_k_mla();
    const int64_t v_head_dim       = hparams.n_embd_head_v_mla();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), { n_embd }, 0);

        if (hparams.is_recr(il)) {
            layer.wqkv        = create_tensor(tn(LLM_TENSOR_ATTN_QKV,    "weight", il), { n_embd, 3 * d_inner }, 0);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { hparams.n_embd_head_la }, TENSOR_NOT_REQUIRED);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { hparams.n_embd_head_la }, TENSOR_NOT_REQUIRED);
            layer.attn_norm_2 = create_tensor(tn(LLM_TENSOR_ATTN_NORM_2, "weight", il), { d_inner }, 0);
            layer.wg          = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", il), { n_embd, d_inner }, 0);
            layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { d_inner, n_embd }, 0);
        } else {
            if (q_lora_rank > 0) {
                layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), { n_embd, q_lora_rank }, 0);
                layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il), { q_lora_rank }, 0);
                layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), { q_lora_rank, n_head * qk_head_dim }, 0);
            } else {
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), { n_embd, n_head * qk_head_dim }, 0);
            }
            layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", il), { n_embd, kv_lora_rank + qk_rope_head_dim }, 0);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", il), { kv_lora_rank }, 0);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", il), { qk_head_dim - qk_rope_head_dim, kv_lora_rank, n_head }, 0);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", il), { kv_lora_rank, v_head_dim, n_head }, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_head * v_head_dim, n_embd }, 0);
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), { n_embd }, 0);
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, n_ff }, 0);
            layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", il), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { n_ff, n_embd }, 0);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", il), { n_embd, n_expert }, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", il), { n_expert }, 0);
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, 0);
            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), { n_embd, hparams.n_ff_exp(), n_expert }, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { hparams.n_ff_exp(), n_embd, n_expert }, 0);
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, 0);
            layer.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", il), { n_embd, hparams.n_ff_shexp }, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", il), { hparams.n_ff_shexp, n_embd }, 0);
        }
    }
}

llama_rope_params llama_model_bailingmoe25::get_rope_params(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params(cparams, il);
    if (il >= 0 && hparams.is_recr(il)) {
        res.type = LLAMA_ROPE_TYPE_NEOX;
    }
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_bailingmoe25::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_bailingmoe25::graph::build_linear_layer(
        llm_graph_input_rs * inp, llm_graph_input_la * la, ggml_tensor * inp_pos, ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t head_dim     = hparams.n_embd_head_la;
    const int64_t d_inner      = head_dim * n_head;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_groups     = hparams.n_norm_groups;

    ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
    const auto part = [&](int i) {
        return ggml_view_3d(ctx0, qkv, head_dim, n_head, n_tokens,
                ggml_row_size(qkv->type, head_dim), qkv->nb[1], ggml_row_size(qkv->type, d_inner) * i);
    };
    ggml_tensor * q = part(0);
    ggml_tensor * k = part(1);
    ggml_tensor * v = part(2);

    if (layer.attn_q_norm) {
        q = build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        k = build_norm(k, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    }
    q = build_rope(q, inp_pos, il);
    k = build_rope(k, inp_pos, il);

    q = ggml_reshape_4d(ctx0, q, head_dim, n_head, n_seq_tokens, n_seqs);
    k = ggml_reshape_4d(ctx0, k, head_dim, n_head, n_seq_tokens, n_seqs);
    v = ggml_reshape_4d(ctx0, ggml_cont(ctx0, v), head_dim, n_head, n_seq_tokens, n_seqs);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);

    // the decay is counted from the second layer
    const float slope_scale = 1.0f - float(il - 1) / float(n_layer - 1) + 1e-5f;

    ggml_tensor * out = build_lightning_attn(inp, la, q, k, v, slope_scale, il);

    out = ggml_scale(ctx0, out, 1.0f / sqrtf(float(head_dim)));
    out = ggml_reshape_3d(ctx0, out, d_inner / n_groups, n_groups, n_tokens);
    out = ggml_rms_norm(ctx0, out, hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, d_inner, n_tokens), layer.attn_norm_2);
    cb(out, "attn_group_norm", il);

    out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, build_lora_mm(layer.wg, cur)));
    out = build_lora_mm(layer.wo, out);
    cb(out, "linear_attn_out", il);
    return out;
}

ggml_tensor * llama_model_bailingmoe25::graph::build_mla_layer(
        llm_graph_input_attn_k * inp, ggml_tensor * inp_pos, ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t qk_head_dim      = hparams.n_embd_head_k_mla();
    const int64_t qk_rope_head_dim = hparams.n_rot();
    const int64_t qk_nope_head_dim = qk_head_dim - qk_rope_head_dim;
    const int64_t kv_lora_rank     = hparams.n_lora_kv;
    const float   kq_scale         = 1.0f / sqrtf(float(qk_head_dim));

    ggml_tensor * q_all;
    if (layer.wq_a) {
        q_all = build_lora_mm(layer.wq_a, cur);
        cb(q_all, "q_a", il);
        q_all = build_norm(q_all, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        cb(q_all, "q_a_norm", il);
        q_all = build_lora_mm(layer.wq_b, q_all);
        cb(q_all, "q_b", il);
    } else {
        q_all = build_lora_mm(layer.wq, cur);
    }
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q_all, qk_nope_head_dim, n_head, n_tokens,
            ggml_row_size(q_all->type, qk_head_dim),
            ggml_row_size(q_all->type, qk_head_dim) * n_head, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q_all, qk_rope_head_dim, n_head, n_tokens,
            ggml_row_size(q_all->type, qk_head_dim),
            ggml_row_size(q_all->type, qk_head_dim) * n_head,
            ggml_row_size(q_all->type, qk_nope_head_dim));

    ggml_tensor * kv_all = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv = ggml_view_2d(ctx0, kv_all, kv_lora_rank, n_tokens,
            ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_all, qk_rope_head_dim, 1, n_tokens,
            ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim),
            ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim),
            ggml_row_size(kv_all->type, kv_lora_rank));

    q_pe = build_rope(q_pe, inp_pos, il);
    k_pe = build_rope(k_pe, inp_pos, il);
    kv = build_norm(kv, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    q_nope = build_lora_mm(layer.wk_b, q_nope);
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

    ggml_tensor * q = ggml_concat(ctx0, q_nope, q_pe, 0);
    kv = ggml_reshape_3d(ctx0, kv, kv_lora_rank, 1, n_tokens);
    ggml_tensor * k = ggml_concat(ctx0, kv, k_pe, 0);

    cur = build_attn(inp, layer.wo, nullptr,
            q, k, kv, nullptr, nullptr, layer.wv_b, kq_scale, il);
    cb(cur, "mla_out", il);
    return cur;
}

llama_model_bailingmoe25::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_lightning_base(params), model(model) {
    GGML_ASSERT(ubatch.n_seqs > 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    auto * inp      = build_inp_mem_hybrid_k();
    auto * inp_rs   = inp->get_recr();
    auto * inp_attn = inp->get_attn();
    auto * la       = build_inp_la();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        const auto & layer = model.layers[il];
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = hparams.is_recr(il)
            ? build_linear_layer(inp_rs, la, inp_pos, cur, il)
            : build_mla_layer(inp_attn, inp_pos, cur, il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up, nullptr,
                    layer.ffn_gate, nullptr,
                    layer.ffn_down, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            ggml_tensor * moe = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
            ggml_tensor * shared = build_ffn(cur,
                    layer.ffn_up_shexp, nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cur = ggml_add(ctx0, moe, shared);
        }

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
