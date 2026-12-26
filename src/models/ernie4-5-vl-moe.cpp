#include "models.h"

#include <algorithm>
#include <array>

// ERNIE 4.5 VL: the ERNIE 4.5 MoE text model with a second set of experts for image tokens and a 3D rope
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/ernie4_5_vl_moe

void llama_model_ernie4_5_vl_moe::load_arch_hparams(llama_model_loader & ml) {
    llama_model_ernie4_5::load_arch_hparams(ml);

    ml.get_key(LLM_KV_EXPERT_VISION_FEED_FORWARD_LENGTH, hparams.n_ff_exp_vision);
    ml.get_arr(LLM_KV_EXPERT_VISION_TOKEN_IDS, vision_token_ids, false);

    const auto & s = hparams.rope_sections;
    if (s[0] <= 0 || s[0] != s[1] || 2*uint32_t(s[0] + s[1] + s[2]) != hparams.n_rot()) {
        throw std::runtime_error(format("rope sections [%d, %d, %d] do not cover %u rope dimensions", s[0], s[1], s[2], hparams.n_rot()));
    }
}

void llama_model_ernie4_5_vl_moe::load_arch_tensors(llama_model_loader & ml) {
    llama_model_ernie4_5::load_arch_tensors(ml);

    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_vis = hparams.n_ff_exp_vision;

    for (int i = hparams.n_layer_dense_lead; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.visexp_ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_GATE_INP,  "weight", i), {n_embd, n_expert}, 0);
        layer.visexp_ffn_gate_exps = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_vis, n_expert}, 0);
        layer.visexp_ffn_down_exps = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_DOWN_EXPS, "weight", i), {n_ff_vis, n_embd, n_expert}, 0);
        layer.visexp_ffn_up_exps   = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_vis, n_expert}, 0);
        layer.ffn_exp_probs_b_vl   = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL,   "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_ernie4_5_vl_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// which experts the tokens of the ubatch use, and the rope factors that pick the pairs of each axis
class llm_graph_input_ernie_vl : public llm_graph_input_i {
public:
    enum experts_type { EXPERTS_TEXT, EXPERTS_VISION, EXPERTS_BOTH };

    llm_graph_input_ernie_vl(const std::vector<int32_t> & vision_ids, const llama_ubatch & ubatch, int32_t n_pair_hw) :
        vision_ids(vision_ids), experts(get_experts(ubatch)), n_pair_hw(n_pair_hw) {}

    void set_input(const llama_ubatch * ubatch) override {
        for (int axis = 0; axis < 3; ++axis) {
            if (!factors[axis]) {
                continue;
            }
            // pairs alternate between height and width, the ones after them are for time
            std::vector<float> data(factors[axis]->ne[0], 1e30f); // a pair of another axis does not rotate
            for (int32_t k = 0; k < (int32_t) data.size(); ++k) {
                const int pair_axis = k >= n_pair_hw ? 0 : 1 + k % 2;
                if (pair_axis == axis) {
                    data[k] = 1.0f;
                }
            }
            ggml_backend_tensor_set(factors[axis], data.data(), 0, ggml_nbytes(factors[axis]));
        }
        if (mask) {
            std::vector<float> data(ubatch->n_tokens);
            for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                data[i] = is_vision(ubatch->token[i]) ? 1.0f : 0.0f;
            }
            ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return experts == get_experts(params.ubatch) && (!mask || mask->ne[1] == params.ubatch.n_tokens);
    }

    bool is_vision(llama_token id) const {
        return std::find(vision_ids.begin(), vision_ids.end(), id) != vision_ids.end();
    }

    experts_type get_experts(const llama_ubatch & ubatch) const {
        if (!ubatch.token) {
            return EXPERTS_VISION;
        }
        const bool any = std::any_of(ubatch.token, ubatch.token + ubatch.n_tokens, [&](llama_token id) { return is_vision(id); });
        return any ? EXPERTS_BOTH : EXPERTS_TEXT;
    }

    const std::vector<int32_t> & vision_ids;
    const experts_type experts;
    const int32_t n_pair_hw;

    ggml_tensor * factors[3] = { nullptr, nullptr, nullptr }; // t, h, w: F32 [n_rot/2]
    ggml_tensor * mask = nullptr;                             // F32 [1, n_tokens], 1 for a token of the vision experts
};

llama_model_ernie4_5_vl_moe::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    const auto & vision_ids = static_cast<const llama_model_ernie4_5_vl_moe &>(model).vision_token_ids;

    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);
    GGML_ASSERT(hparams.n_moe_layer_step > 0);

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    // [t, h, w, 0]
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto inp_vl = std::make_unique<llm_graph_input_ernie_vl>(vision_ids, ubatch, hparams.rope_sections[0] + hparams.rope_sections[1]);
    const auto experts = inp_vl->experts;
    if (experts == llm_graph_input_ernie_vl::EXPERTS_VISION) {
        for (auto & factors : inp_vl->factors) {
            factors = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_rot/2);
            ggml_set_input(factors);
            cb(factors, "inp_rope_factors", -1);
        }
    }
    if (experts == llm_graph_input_ernie_vl::EXPERTS_BOTH) {
        inp_vl->mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_input(inp_vl->mask);
        cb(inp_vl->mask, "inp_vision_mask", -1);
    }
    const std::array<ggml_tensor *, 3> factors = { inp_vl->factors[0], inp_vl->factors[1], inp_vl->factors[2] };
    ggml_tensor * mask = inp_vl->mask;
    res->add_input(std::move(inp_vl));

    // the three positions of a text token are the same, so one rope is enough
    const auto build_rope_3d = [&](ggml_tensor * cur) {
        for (int axis = 0; axis < (factors[0] ? 3 : 1); ++axis) {
            ggml_tensor * pos = ggml_view_1d(ctx0, inp_pos, n_tokens, axis*n_tokens*ggml_element_size(inp_pos));
            cur = ggml_rope_ext(ctx0, cur, pos, factors[axis], n_rot, GGML_ROPE_TYPE_NORMAL, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
        }
        return cur;
    };

    ggml_tensor * cur;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope_3d(Qcur);
            Kcur = build_rope_3d(Kcur);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn, layer.wo, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            cb(cur, "attn_out", il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            if (mask) {
                mask = ggml_get_rows(ctx0, mask, inp_out_ids);
            }
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const bool is_moe_layer = (uint32_t) il >= hparams.n_layer_dense_lead && (il + 1) % hparams.n_moe_layer_step == 0;

        if (!is_moe_layer) {
            cur = build_ffn(cur,
                    layer.ffn_up, NULL,
                    layer.ffn_gate, NULL,
                    layer.ffn_down, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            ggml_tensor * out_text   = nullptr;
            ggml_tensor * out_vision = nullptr;

            if (experts != llm_graph_input_ernie_vl::EXPERTS_VISION) {
                out_text = build_moe_ffn(cur,
                        layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_exp_probs_b,
                        n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale,
                        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
                cb(out_text, "ffn_moe_out", il);
            }
            if (experts != llm_graph_input_ernie_vl::EXPERTS_TEXT) {
                out_vision = build_moe_ffn(cur,
                        layer.visexp_ffn_gate_inp, layer.visexp_ffn_up_exps, layer.visexp_ffn_gate_exps, layer.visexp_ffn_down_exps,
                        layer.ffn_exp_probs_b_vl,
                        n_expert, n_expert_used, LLM_FFN_SILU, true, hparams.expert_weights_scale,
                        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
                cb(out_vision, "ffn_moe_vision_out", il);
            }

            ggml_tensor * moe_out = out_text ? out_text : out_vision;
            if (out_text && out_vision) {
                moe_out = ggml_add(ctx0, out_text, ggml_mul(ctx0, ggml_sub(ctx0, out_vision, out_text), mask));
            }

            if (hparams.n_ff_shexp > 0) {
                ggml_tensor * ffn_shexp = build_ffn(cur,
                        layer.ffn_up_shexp, NULL,
                        layer.ffn_gate_shexp, NULL,
                        layer.ffn_down_shexp, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                moe_out = ggml_add(ctx0, moe_out, ffn_shexp);
            }
            cur = moe_out;
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
