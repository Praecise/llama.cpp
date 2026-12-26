#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <map>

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

    // mscale and mscale_all_dim are equal, so the yarn magnitude cancels out
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL, hparams.rope_yarn_log_mul, false);

    // Flash Lite adds hashed embeddings of the last tokens to the token embedding
    if (ml.get_key(LLM_KV_PLE_NGRAM_SIZE, hparams.ple_ngram_size, false) && hparams.ple_ngram_size > 0) {
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,           hparams.ple_eos_token_id);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);

        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t n_heads = uint64_t(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (n_heads == 0 || n_heads > LLAMA_MAX_PLE_HEADS || hparams.ple_head_dim == 0) {
            throw std::runtime_error("invalid n-gram embedding tables");
        }
        hparams.ple_n_heads = uint32_t(n_heads);

        std::vector<uint64_t> offsets;
        std::vector<uint64_t> sizes;
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, sizes);
        if (offsets.size() != n_heads || sizes.size() != n_heads) {
            throw std::runtime_error("the n-gram embedding tables do not match the number of heads");
        }
        for (size_t h = 0; h < n_heads; ++h) {
            if (sizes[h] == 0 || offsets[h] > INT32_MAX || sizes[h] > INT32_MAX - offsets[h]) {
                throw std::runtime_error(format("n-gram embedding table %zu does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = uint32_t(offsets[h]);
            hparams.ple_head_vocab_sizes[h] = uint32_t(sizes[h]);
        }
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

    if (hparams.ple_n_heads > 0) {
        int64_t n_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            n_rows = std::max(n_rows, int64_t(hparams.ple_head_offsets[h]) + hparams.ple_head_vocab_sizes[h]);
        }
        per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {hparams.ple_head_dim, n_rows}, TENSOR_READ_LAZY);
        per_layer_model_proj = create_tensor(tn(LLM_TENSOR_PER_LAYER_MODEL_PROJ, "weight", 0), {int64_t(hparams.ple_head_dim) * hparams.ple_n_heads, n_embd}, 0);
    }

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

// rows of the hashed embeddings of each token and the tokens before it
class llm_graph_input_longcat_ngram : public llm_graph_input_i {
public:
    llm_graph_input_longcat_ngram(const llama_model & model, const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_longcat_ngram() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_context *>(params.mctx);
        return params.ubatch.token && rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr; // I32 [ple_n_heads * n_tokens]

    const llama_model & model;
    const llama_kv_cache_context * mctx;
};

void llm_graph_input_longcat_ngram::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_gram   = hparams.ple_ngram_size;
    const int64_t  n_prev   = n_gram - 1;
    const int64_t  n_heads  = hparams.ple_n_heads;
    const int64_t  per_gram = hparams.ple_heads_per_ngram;
    const uint64_t n_vocab  = model.vocab.n_tokens();
    const auto     eos      = (llama_token) hparams.ple_eos_token_id;

    GGML_ASSERT(ubatch->token);
    for (int64_t i = 0; i < n_tokens; ++i) {
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // the tokens before each token, oldest first
    std::vector<llama_token> prev;
    if (mctx) {
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(ubatch->token[i]);
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    std::vector<int32_t> idx(n_heads * n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // an end-of-text token and everything before it, or a missing token, count as 0
        std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> ctx = {};
        ctx[0] = (uint64_t) ubatch->token[i];
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = prev[i*n_prev + (n_prev - s)];
            if (t < 0 || t == eos) {
                break;
            }
            ctx[s] = (uint64_t) t;
        }

        for (int64_t h = 0; h < n_heads; ++h) {
            // the last n tokens as the digits of a number in base n_vocab, modulo the size of the table
            const uint64_t size = hparams.ple_head_vocab_sizes[h];
            const int64_t  n    = 2 + h / per_gram;
            uint64_t sum = 0;
            for (int64_t s = n - 1; s >= 0; --s) {
                sum = (sum * n_vocab + ctx[s]) % size;
            }
            idx[i*n_heads + h] = (int32_t) (sum + hparams.ple_head_offsets[h]);
        }
    }

    if (model.can_prefetch.count(model.per_layer_tok_embd)) {
        llama_prefetch_rows(model.per_layer_tok_embd, idx.data(), idx.size());
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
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

    if (hparams.ple_n_heads > 0 && ubatch.token) {
        const int64_t n_heads = hparams.ple_n_heads;

        auto inp = std::make_unique<llm_graph_input_longcat_ngram>(model, inp_attn->mctx);
        inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(inp->rows);

        ggml_tensor * ngram = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->rows);
        res->add_input(std::move(inp));

        ngram = ggml_reshape_2d(ctx0, ngram, hparams.ple_head_dim * n_heads, n_tokens);
        ngram = build_lora_mm(model.per_layer_model_proj, ngram);
        cb(ngram, "ngram_embd", -1);

        inpL = ggml_scale(ctx0, ggml_add(ctx0, inpL, ngram), 1.0f / float(1 + n_heads));
        cb(inpL, "inp_ngram", -1);
    }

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
