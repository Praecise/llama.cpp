#include "models.h"
#include "../mtmd-audio.h"

#include <cmath>
#include <map>

// step table of get_epss_timesteps() in units of 1/32, linspace for the other counts, then sway sampling (coef -1)
std::vector<float> mtmd_graph_ming_tts_gen::t_span(int n_steps) {
    static const std::map<int, std::vector<int>> epss = {
        {  5, { 0, 2, 4, 8, 16, 32 } },
        {  6, { 0, 2, 4, 6, 8, 16, 32 } },
        {  7, { 0, 2, 4, 6, 8, 16, 24, 32 } },
        { 10, { 0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32 } },
        { 12, { 0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32 } },
        { 16, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32 } },
    };
    const auto it = epss.find(n_steps);
    std::vector<float> t(n_steps + 1);
    for (int i = 0; i <= n_steps; i++) {
        const double x = it != epss.end() ? it->second[i] / 32.0 : (double) i / n_steps;
        t[i] = (float) (1.0 - std::cos(M_PI / 2 * x));
    }
    return t;
}

// SinusPositionEmbedding with scale 1000: [sin, cos], the frequency step divides by half - 1
std::vector<float> mtmd_graph_ming_tts_gen::time_embd(int n_steps, int n_dim) {
    const std::vector<float> t = t_span(n_steps);
    const int half = n_dim / 2;
    std::vector<float> out((size_t) n_dim * n_steps);
    for (int s = 0; s < n_steps; s++) {
        for (int j = 0; j < half; j++) {
            const double a = 1000.0 * t[s] * std::exp(-std::log(10000.0) * j / (half - 1));
            out[(size_t) s * n_dim + j]        = (float) std::sin(a);
            out[(size_t) s * n_dim + half + j] = (float) std::cos(a);
        }
    }
    return out;
}

ggml_tensor * mtmd_graph_ming_tts_gen::inp_pos(const char * name, int n) const {
    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
    ggml_set_name(pos, name);
    ggml_set_input(pos);
    return pos;
}

ggml_tensor * mtmd_graph_ming_tts_gen::tfm(ggml_tensor * x, const std::vector<mtmd_layer> & layers, ggml_tensor * norm_w, ggml_tensor * pos,
                                           ggml_tensor * mask, int n_head, int n_head_kv, int rope_type, float rope_theta) const {
    const int64_t n_tok    = x->ne[1];
    const int64_t n_seq    = x->ne[2];
    const float   kq_scale = 1.0f / sqrtf((float) head_dim);

    for (size_t il = 0; il < layers.size(); il++) {
        const auto & layer = layers[il];
        ggml_tensor * cur = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);

        ggml_tensor * q = ggml_add(ctx0, build_mm(layer.q_w, cur), layer.q_b);
        ggml_tensor * k = ggml_add(ctx0, build_mm(layer.k_w, cur), layer.k_b);
        ggml_tensor * v = ggml_add(ctx0, build_mm(layer.v_w, cur), layer.v_b);
        q = ggml_reshape_4d(ctx0, q, head_dim, n_head,    n_tok, n_seq);
        k = ggml_reshape_4d(ctx0, k, head_dim, n_head_kv, n_tok, n_seq);
        v = ggml_reshape_4d(ctx0, v, head_dim, n_head_kv, n_tok, n_seq);
        q = ggml_rope_ext(ctx0, q, pos, nullptr, head_dim, rope_type, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx0, k, pos, nullptr, head_dim, rope_type, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        cur = build_attn(layer.o_w, layer.o_b, q, k, v, mask, kq_scale, (int) il);
        x = ggml_add(ctx0, x, ggml_reshape_3d(ctx0, cur, cur->ne[0], n_tok, n_seq));

        cur = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);
        cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, nullptr, layer.ff_down_w, layer.ff_down_b,
                        layer.ff_gate_w ? FFN_SILU : FFN_GELU, (int) il);
        x = ggml_add(ctx0, x, cur);
    }
    return build_norm(x, norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
}

// Euler solver from noise (t = 0) to the latent (t = 1), see CFM.sample(), then the backbone input row of the latent
void mtmd_graph_ming_tts_gen::build_flow() {
    const auto &  m      = model.ming_tts;
    const int64_t n_embd = hparams.n_embd;
    const int64_t n_text = m.cond_w->ne[0];

    auto input = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    ggml_tensor * h_state = input("inp_raw",   n_text,   1);
    ggml_tensor * prev    = input("inp_cond",  n_latent, 1);       // latent of the previous row
    ggml_tensor * noise   = input("inp_noise", n_latent, 1);
    ggml_tensor * sde     = input("inp_sde",   n_latent, n_steps); // already scaled, all zeros at temperature 0
    ggml_tensor * temb    = input("inp_temb",  n_time,   n_steps);
    ggml_tensor * pos     = inp_pos("inp_pos_dit", n_dit_tok);

    // logit(stop) - logit(continue)
    ggml_tensor * s = ggml_add(ctx0, build_mm(m.stop_w, h_state), m.stop_b);
    s = ggml_sub(ctx0, ggml_view_1d(ctx0, s, 1, ggml_element_size(s)), ggml_view_1d(ctx0, s, 1, 0));
    ggml_set_name(s, "out_eos_score");
    ggml_set_output(s);
    ggml_build_forward_expand(gf, s);

    // the unconditional branch embeds a zero condition, which leaves the bias
    ggml_tensor * c  = ggml_add(ctx0, build_mm(m.cond_w, h_state), m.cond_b);
    ggml_tensor * c0 = ggml_reshape_2d(ctx0, m.cond_b, n_embd, 1);

    temb = ggml_silu(ctx0, ggml_add(ctx0, build_mm(m.time0_w, temb), m.time0_b));
    temb = ggml_add(ctx0, build_mm(m.time1_w, temb), m.time1_b);
    ggml_tensor * prev_tok = ggml_add(ctx0, build_mm(m.dit_in_w, prev), m.dit_in_b);

    const std::vector<float> t = t_span(n_steps);
    ggml_tensor * x = noise;
    for (int i = 0; i < n_steps; i++) {
        ggml_tensor * t_tok = ggml_view_2d(ctx0, temb, n_embd, 1, temb->nb[1], (size_t) i * temb->nb[1]);
        ggml_tensor * x_tok = ggml_add(ctx0, build_mm(m.dit_in_w, x), m.dit_in_b);
        ggml_tensor * tail  = ggml_concat(ctx0, prev_tok, x_tok, 1);
        ggml_tensor * h = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, ggml_concat(ctx0, ggml_add(ctx0, t_tok, c),  tail, 1), n_embd, n_dit_tok, 1),
            ggml_reshape_3d(ctx0, ggml_concat(ctx0, ggml_add(ctx0, t_tok, c0), tail, 1), n_embd, n_dit_tok, 1), 2);
        h = tfm(h, model.layers, m.dit_norm_w, pos, nullptr, hparams.n_head, hparams.n_head, GGML_ROPE_TYPE_NORMAL, dit_rope_theta);
        // the last token of both branches is the velocity
        h = ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_embd, 2, h->nb[2], (size_t) (n_dit_tok - 1) * h->nb[1]));
        h = ggml_add(ctx0, build_mm(m.dit_out_w, h), m.dit_out_b); // [n_latent, 2]
        ggml_tensor * v_c = ggml_view_2d(ctx0, h, n_latent, 1, h->nb[1], 0);
        ggml_tensor * v_u = ggml_view_2d(ctx0, h, n_latent, 1, h->nb[1], h->nb[1]);
        ggml_tensor * v   = ggml_add(ctx0, v_c, ggml_scale(ctx0, ggml_sub(ctx0, v_c, v_u), cfg_scale));
        x = ggml_add(ctx0, x, ggml_scale(ctx0, v, t[i + 1] - t[i]));
        x = ggml_add(ctx0, x, ggml_view_2d(ctx0, sde, n_latent, 1, sde->nb[1], (size_t) i * sde->nb[1]));
    }
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    // aggregator: [cls, latent], the output of the cls token is the next backbone input row, the last node
    ggml_tensor * a = ggml_add(ctx0, build_mm(m.agg_in_w, x), m.agg_in_b);
    a = ggml_concat(ctx0, ggml_reshape_2d(ctx0, m.agg_cls, n_embd, 1), a, 1);
    a = ggml_reshape_3d(ctx0, a, n_embd, 2, 1);
    a = tfm(a, m.agg_layers, m.agg_norm_w, inp_pos("inp_pos_enc", 2), nullptr, hparams.n_head, hparams.n_head, GGML_ROPE_TYPE_NORMAL, dit_rope_theta);
    a = ggml_cont(ctx0, ggml_view_2d(ctx0, a, n_embd, 1, a->nb[1], 0));
    ggml_build_forward_expand(gf, ggml_add(ctx0, build_mm(m.agg_out_w, a), m.agg_out_b));
}

// audio decoder: latents -> n_up frames each -> causal Qwen2 layers with a sliding window -> STFT coefficients
void mtmd_graph_ming_tts_gen::build_dec() {
    const auto &  m      = model.ming_tts;
    const int64_t n_embd = m.dec_in_w->ne[1];
    const int64_t n_out  = n_up * n_frames;

    ggml_tensor * x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_latent, n_frames);
    ggml_set_name(x, "inp_feats");
    ggml_set_input(x);
    x = ggml_add(ctx0, build_mm(m.dec_in_w, x), m.dec_in_b);

    // torch linear upsampling, align_corners = False
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    x = ggml_interpolate(ctx0, x, n_out, n_embd, 1, 1, GGML_SCALE_MODE_BILINEAR);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));

    ggml_tensor * mask = build_inp_attn_mask(n_out, n_out);
    x = ggml_reshape_3d(ctx0, x, n_embd, n_out, 1);
    x = tfm(x, m.dec_layers, m.dec_norm_w, inp_pos("inp_pos_dec", (int) n_out), mask, (int) (n_embd / head_dim),
            (int) (m.dec_layers[0].k_w->ne[1] / head_dim), GGML_ROPE_TYPE_NEOX, dec_rope_theta);
    x = ggml_add(ctx0, build_mm(m.dec_out_w, ggml_reshape_2d(ctx0, x, n_embd, n_out)), m.dec_out_b);

    // log-magnitudes, then phases
    const int64_t n_bins = m.dec_out_w->ne[1] / 2;
    ggml_tensor * mag   = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_bins, n_out, x->nb[1], 0));
    ggml_tensor * phase = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_bins, n_out, x->nb[1], n_bins * sizeof(float)));
    mag = ggml_clamp(ctx0, ggml_exp(ctx0, mag), 0.0f, 100.0f);
    ggml_tensor * re = ggml_reshape_3d(ctx0, ggml_mul(ctx0, mag, ggml_cos(ctx0, phase)), 1, n_bins, n_out);
    ggml_tensor * im = ggml_reshape_3d(ctx0, ggml_mul(ctx0, mag, ggml_sin(ctx0, phase)), 1, n_bins, n_out);
    x = ggml_concat(ctx0, re, im, 0);
    ggml_set_name(x, "out_audio");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
}

// ISTFT with padding = "same": (n_fft - hop) / 2 samples go on each side
void mtmd_graph_ming_tts_gen::decode_spectrum(const mtmd_model & model, const std::vector<float> & spectrum, std::vector<float> & pcm) {
    const int    n_vals = (int) model.ming_tts.dec_out_w->ne[1];
    const int    hop    = model.hparams.audio_hop_len;
    const size_t n      = spectrum.size() / n_vals;
    mtmd_audio_streaming_istft istft(n_vals - 2, hop);
    pcm.clear();
    for (size_t i = 0; i < n; i++) {
        const auto frame = istft.process_frame(spectrum.data() + i * n_vals);
        pcm.insert(pcm.end(), frame.begin(), frame.end());
    }
    const auto tail = istft.flush();
    pcm.insert(pcm.end(), tail.begin(), tail.end());
    pcm.resize(n * hop);
}

ggml_cgraph * mtmd_graph_ming_tts_gen::build() {
    switch (gen_process) {
        case MTMD_SUBCTX_GEN_PROCESS_GEN_CODE: build_flow(); break;
        case MTMD_SUBCTX_GEN_PROCESS_GEN_WAV:  build_dec();  break;
        default: GGML_ABORT("ming_tts: unknown gen_process");
    }
    return gf;
}
