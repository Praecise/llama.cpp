#include "models.h"
#include "llama-memory-recurrent.h"

#include <limits>

class llm_graph_input_la : public llm_graph_input_i {
public:
    llm_graph_input_la(const llama_hparams & hparams) : hparams(hparams) {}

    void set_input(const llama_ubatch * ubatch) override {
        // this operates on assumption that we have an equal ubatch split

        const int64_t n_head = hparams.n_head();
        const int32_t n_seqs = ubatch->n_seqs;
        const int32_t n_seqs_unq = ubatch->n_seqs_unq;
        const int32_t n_tokens = ubatch->n_tokens;
        const int32_t n_seq_tokens = ubatch->n_seq_tokens;

        std::vector<llama_pos> p0(n_seqs_unq);
        std::fill(p0.begin(), p0.end(), std::numeric_limits<llama_pos>::max());

        // get lowest token position in a ubatch for each stream
        for (int i = 0; i < n_tokens; ++i) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            int32_t seq_idx = ubatch->seq_idx[seq_id];
            llama_pos pos = ubatch->pos[i];
            if (p0[seq_idx] > pos) {
                p0[seq_idx] = pos;
            }
        }

        if (inp_slopes) {
            GGML_ASSERT(ggml_backend_buffer_is_host(inp_slopes->buffer));

            float * data = (float *) inp_slopes->data;

            float start = powf(2, -powf(2, -(log2f(n_head) - 3)));
            float ratio = start;

            for (int h = 0; h < n_head; ++h) {
                data[h] = start * powf(ratio, h);
            }
        }

        if (inp_q_decay) {
            GGML_ASSERT(ggml_backend_buffer_is_host(inp_q_decay->buffer));

            float * slopes = (float *) inp_slopes->data;
            float * data = (float *) inp_q_decay->data;

            for (int s = 0; s < n_seqs; ++s) {
                for (int i = 0; i < n_seq_tokens; ++i) {
                    llama_seq_id seq_id = ubatch->seq_id[s * n_seq_tokens + i][0];
                    int32_t seq_idx = ubatch->seq_idx[seq_id];
                    llama_pos pos = ubatch->pos[s * n_seq_tokens + i];
                    int pos_rel = pos - p0[seq_idx];

                    for (int h = 0; h < n_head; ++h) {
                        data[seq_idx * n_head * n_seq_tokens + i * n_head + h] = -slopes[h] * (pos_rel + 1);
                    }
                }
            }
        }

        if (inp_k_decay) {
            GGML_ASSERT(ggml_backend_buffer_is_host(inp_k_decay->buffer));

            float * slopes = (float *) inp_slopes->data;
            float * data = (float *) inp_k_decay->data;

            for (int s = 0; s < n_seqs; ++s) {
                for (int i = 0; i < n_seq_tokens; ++i) {
                    llama_seq_id seq_id = ubatch->seq_id[s * n_seq_tokens + i][0];
                    int32_t seq_idx = ubatch->seq_idx[seq_id];
                    llama_pos pos = ubatch->pos[s * n_seq_tokens + i];
                    int pos_rel = pos - p0[seq_idx];

                    for (int h = 0; h < n_head; ++h) {
                        data[seq_idx * n_head * n_seq_tokens + i * n_head + h] = -slopes[h] * (n_seq_tokens - pos_rel - 1);
                    }
                }
            }
        }

        if (inp_diag_decay) {
            GGML_ASSERT(ggml_backend_buffer_is_host(inp_diag_decay->buffer));

            float * slopes = (float *) inp_slopes->data;
            float * data = (float *) inp_diag_decay->data;

            for (int s = 0; s < n_seqs; ++s) {
                for (int h = 0; h < n_head; ++h) {
                    for (int j = 0; j < n_seq_tokens; ++j) {
                        llama_seq_id seq_id = ubatch->seq_id[s * n_seq_tokens + j][0];
                        int32_t seq_idx = ubatch->seq_idx[seq_id];
                        llama_pos pos_j = ubatch->pos[s * n_seq_tokens + j];
                        int pos_rel_j = pos_j - p0[seq_idx];

                        for (int i = 0; i < n_seq_tokens; ++i) {
                            llama_pos pos_i = ubatch->pos[s * n_seq_tokens + i];
                            int pos_rel_i = pos_i - p0[seq_idx];

                            int index = pos_rel_j - pos_rel_i;
                            float s_index = index >= 0 ? -slopes[h] * index : -INFINITY;
                            data[seq_idx * n_head * n_seq_tokens * n_seq_tokens + h * n_seq_tokens * n_seq_tokens + j * n_seq_tokens + i] = s_index;
                        }
                    }
                }
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        bool res = true;

        res &= (   inp_q_decay &&    inp_q_decay->ne[2] == params.ubatch.n_seq_tokens);
        res &= (   inp_k_decay &&    inp_k_decay->ne[2] == params.ubatch.n_seq_tokens);
        res &= (inp_diag_decay && inp_diag_decay->ne[1] == params.ubatch.n_seq_tokens);

        return res;
    }

    const llama_hparams hparams;

    ggml_tensor * inp_slopes     = nullptr; // F32 [n_head]
    ggml_tensor * inp_q_decay    = nullptr; // F32 [1, n_head, n_batch]
    ggml_tensor * inp_k_decay    = nullptr; // F32 [1, n_head, n_batch]
    ggml_tensor * inp_diag_decay = nullptr; // F32 [n_batch, n_batch, n_head]
};

llm_build_lightning_base::llm_build_lightning_base(const llm_graph_params & params) : llm_graph_context(params) {}

llm_graph_input_la * llm_build_lightning_base::build_inp_la() {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // the slopes are a geometric series only for a power of two
    GGML_ASSERT(n_head > 0 && (n_head & (n_head - 1)) == 0);

    auto inp = std::make_unique<llm_graph_input_la>(hparams);

    inp->inp_slopes = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head);
    ggml_set_input(inp->inp_slopes);
    cb(inp->inp_slopes, "slopes", -1);

    inp->inp_q_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    ggml_set_input(inp->inp_q_decay);
    cb(inp->inp_q_decay, "q_decay_exp", -1);

    inp->inp_k_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    ggml_set_input(inp->inp_k_decay);
    cb(inp->inp_k_decay, "k_decay_exp", -1);

    // [TAG_RESERVE_DIAG_DECAY]
    inp->inp_diag_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_seq_tokens, n_seq_tokens, n_head, n_seqs);
    ggml_set_input(inp->inp_diag_decay);
    cb(inp->inp_diag_decay, "diag_decay_exp", -1);

    return (llm_graph_input_la *) res->add_input(std::move(inp));
}

ggml_tensor * llm_build_lightning_base::build_lightning_attn(
        llm_graph_input_rs * inp_rs,
        llm_graph_input_la * la,
        ggml_tensor *        Qcur,
        ggml_tensor *        Kcur,
        ggml_tensor *        Vcur,
        float                slope_scale,
        int                  il) {
    const int64_t n_embd_head  = Qcur->ne[0];
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const auto * mctx_cur = inp_rs->mctx;
    const auto kv_head = mctx_cur->get_head();

    // TODO unneeded - any way to make conv states optional in recurrent memory?
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_state_all  = build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), n_seqs);
    ggml_build_forward_expand(gf, conv_state_all);

    ggml_tensor * slope_rate = ggml_scale(ctx0, la->inp_slopes, slope_scale);
    cb(slope_rate, "slope_rate", il);

    // get previous KV
    ggml_tensor * la_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp_rs, la_states_all, hparams.n_embd_s(), n_seqs);

    ggml_tensor * kv_old = ggml_reshape_4d(ctx0, state, n_embd_head, n_embd_head, n_head, n_seqs);
    cb(kv_old, "kv_old", il);

    ggml_tensor * qkv = nullptr;
    ggml_tensor * kv_new = nullptr;
    {
        // lightning attention

        ggml_tensor *    q_decay_exp = la->inp_q_decay;
        ggml_tensor *    k_decay_exp = la->inp_k_decay;
        ggml_tensor * diag_decay_exp = la->inp_diag_decay;

        ggml_tensor *    q_decay = ggml_exp(ctx0, ggml_scale(ctx0, q_decay_exp, slope_scale));
        cb(q_decay, "q_decay", il);
        ggml_tensor *    k_decay = ggml_exp(ctx0, ggml_scale(ctx0, k_decay_exp, slope_scale));
        cb(k_decay, "k_decay", il);
        ggml_tensor * diag_decay = ggml_exp(ctx0, ggml_scale(ctx0, diag_decay_exp, slope_scale));
        cb(diag_decay, "diag_decay", il);

        ggml_tensor * q_s = ggml_mul(ctx0, Qcur, q_decay);
        cb(q_s, "q_s", il);

        ggml_tensor * q_s_trans = ggml_permute(ctx0, q_s, 0, 2, 1, 3);
        cb(q_s_trans, "q_s_trans", il);

        ggml_tensor * qkv_none_diag = ggml_mul_mat(ctx0, kv_old, q_s_trans);
        cb(qkv_none_diag, "qkv_none_diag", il);

        ggml_tensor * q_trans = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        cb(q_trans, "q_trans", il);

        ggml_tensor * k_trans = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
        cb(k_trans, "k_trans", il);

        ggml_tensor * qk = ggml_mul_mat(ctx0, k_trans, q_trans);
        cb(qk, "qk", il);

        qk = ggml_mul(ctx0, qk, diag_decay);
        cb(qk, "qk_s", il);

        ggml_tensor * v_trans = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 2, 0, 3));
        cb(v_trans, "v_trans", il);

        ggml_tensor * qkv_diag = ggml_mul_mat(ctx0, v_trans, qk);
        cb(qkv_diag, "qkv_diag", il);

        qkv = ggml_add(ctx0, qkv_none_diag, qkv_diag);
        cb(qkv, "qkv", il);

        ggml_build_forward_expand(gf, qkv);

        ggml_tensor * slopes_neg = ggml_scale(ctx0, slope_rate, -1.0*n_seq_tokens);
        cb(slopes_neg, "slopes_neg", il);

        ggml_tensor * block_decay = ggml_exp(ctx0, slopes_neg);
        cb(block_decay, "block_decay", il);

        ggml_tensor * block_decay_3d = ggml_reshape_3d(ctx0, block_decay, 1, 1, n_head);
        cb(block_decay_3d, "block_decay_3d", il);

        ggml_tensor * kv_old_s = ggml_mul(ctx0, kv_old, block_decay_3d);
        cb(kv_old_s, "kv_old_s", il);

        ggml_tensor * k_after_decay = ggml_mul(ctx0, Kcur, k_decay);
        cb(k_after_decay, "k_after_decay", il);

        ggml_tensor * k_after_decay_trans = ggml_cont(ctx0, ggml_permute(ctx0, k_after_decay, 1, 2, 0, 3));
        cb(k_after_decay_trans, "k_after_decay_trans", il);

        ggml_tensor * kv_cur = ggml_mul_mat(ctx0, k_after_decay_trans, v_trans);
        cb(kv_cur, "kv_cur", il);

        kv_new = ggml_add(ctx0, kv_old_s, kv_cur);
        cb(kv_new, "kv_new", il);
    }

    // store new KV
    ggml_build_forward_expand(gf,
                             ggml_cpy(ctx0, kv_new,
                                      ggml_view_1d(ctx0, la_states_all, hparams.n_embd_s() * n_seqs,
                                                   kv_head * hparams.n_embd_s() * ggml_element_size(la_states_all))));

    qkv = ggml_cont(ctx0, ggml_permute(ctx0, qkv, 0, 2, 1, 3));
    cb(qkv, "qkv_permuted", il);

    return ggml_reshape_4d(ctx0, qkv, qkv->ne[0]*qkv->ne[1], qkv->ne[2], 1, qkv->ne[3]);
}
