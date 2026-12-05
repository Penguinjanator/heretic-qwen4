#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

struct CaptureState {
    int n_layers = 40;
    int n_embd = 2048;
    bool printed_shape = false;
    std::vector<float> layer_vecs;
    std::vector<int> captured_mask;
    std::vector<float> tmp_buf;
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<CaptureState *>(user_data);
    if (!t || !t->name) {
        return false;
    }
    if (std::strncmp(t->name, "l_last-", 7) != 0) {
        return false;
    }
    if (ask) {
        return true;
    }

    int il = std::atoi(t->name + 7);
    if (il < 0 || il >= st->n_layers) {
        return true;
    }

    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const size_t total_elems = static_cast<size_t>(ggml_nelements(t));
    if (!st->printed_shape) {
        std::fprintf(stderr, "[CAPTURE] tensor %s type=%d ne=[%lld, %lld, %lld, %lld]\n",
                     t->name, static_cast<int>(t->type),
                     static_cast<long long>(ne0), static_cast<long long>(ne1),
                     static_cast<long long>(ne2), static_cast<long long>(t->ne[3]));
        st->printed_shape = true;
    }
    if (t->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "[CAPTURE] unexpected non-F32 type %d on %s\n", static_cast<int>(t->type), t->name);
        return true;
    }

    int hc = 1;
    int64_t row_elems = 0;
    size_t byte_offset = 0;

    if (ne0 == st->n_embd * 4 && ne2 == 1) {
        hc = 4;
        row_elems = ne0;
        int64_t last_tok = ne1 - 1;
        byte_offset = static_cast<size_t>(last_tok) * static_cast<size_t>(row_elems) * sizeof(float);
    } else if (ne0 == st->n_embd && ne1 == 4) {
        hc = 4;
        row_elems = ne0 * ne1;
        int64_t last_tok = ne2 - 1;
        byte_offset = static_cast<size_t>(last_tok) * static_cast<size_t>(row_elems) * sizeof(float);
    } else if (ne0 == st->n_embd && ne2 == 1) {
        hc = 1;
        row_elems = ne0;
        int64_t last_tok = ne1 - 1;
        byte_offset = static_cast<size_t>(last_tok) * static_cast<size_t>(row_elems) * sizeof(float);
    } else {
        std::fprintf(stderr, "[CAPTURE] unexpected shape on %s: [%lld,%lld,%lld] (total=%zu)\n",
                     t->name, static_cast<long long>(ne0), static_cast<long long>(ne1),
                     static_cast<long long>(ne2), total_elems);
        return true;
    }

    st->tmp_buf.resize(static_cast<size_t>(row_elems));
    ggml_backend_tensor_get(t, st->tmp_buf.data(), byte_offset, static_cast<size_t>(row_elems) * sizeof(float));

    float * dst = st->layer_vecs.data() + static_cast<size_t>(il) * static_cast<size_t>(st->n_embd);
    if (hc == 4) {
        const float inv = 0.25f;
        for (int d = 0; d < st->n_embd; ++d) {
            dst[d] = (st->tmp_buf[d] + st->tmp_buf[st->n_embd + d] +
                      st->tmp_buf[2 * st->n_embd + d] + st->tmp_buf[3 * st->n_embd + d]) * inv;
        }
    } else {
        std::memcpy(dst, st->tmp_buf.data(), static_cast<size_t>(st->n_embd) * sizeof(float));
    }
    st->captured_mask[il] = 1;
    return true;
}

static std::vector<std::string> read_nul_prompts(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open prompts file: %s\n", path.c_str());
        std::exit(1);
    }
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < all.size()) {
        size_t nxt = all.find('\0', pos);
        if (nxt == std::string::npos) {
            if (pos < all.size()) {
                out.push_back(all.substr(pos));
            }
            break;
        }
        out.push_back(all.substr(pos, nxt - pos));
        pos = nxt + 1;
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(
            stderr,
            "Usage: %s <model.gguf> <prompts.nul|@manifest.tsv> <out.f32|-> [n_threads=12] [ngl=99] [cpu_moe=1]\n"
            "  Set LLAMA_BACKEND_DIR to load ggml backend plugins from a custom llama.cpp bin directory.\n",
            argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string input_arg = argv[2];
    const std::string out_arg = argv[3];
    const int n_threads = argc >= 5 ? std::atoi(argv[4]) : 12;
    const int ngl = argc >= 6 ? std::atoi(argv[5]) : 99;
    const bool cpu_moe = argc >= 7 ? (std::atoi(argv[6]) != 0) : true;

    std::vector<std::pair<std::string, std::string>> jobs;
    if (!input_arg.empty() && input_arg[0] == '@') {
        std::ifstream mf(input_arg.substr(1));
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty()) continue;
            size_t tab = line.find('\t');
            if (tab != std::string::npos) {
                jobs.emplace_back(line.substr(0, tab), line.substr(tab + 1));
            }
        }
    } else {
        jobs.emplace_back(input_arg, out_arg);
    }
    std::fprintf(stderr, "[INIT] %zu capture job(s), threads=%d, ngl=%d, cpu_moe=%d\n",
                 jobs.size(), n_threads, ngl, cpu_moe ? 1 : 0);

    const char * backend_dir = std::getenv("LLAMA_BACKEND_DIR");
    if (backend_dir && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.use_extra_bufts = (ngl > 0);
    mparams.lazy_mode = LLAMA_LAZY_MODE_AUTO;

    llama_model_tensor_buft_override cpu_overrides[3];
    if (ngl > 0 && cpu_moe) {
        cpu_overrides[0] = { "token_embd\\.weight", ggml_backend_cpu_buffer_type() };
        cpu_overrides[1] = { "blk\\..*\\.ffn_.*_exps\\.", ggml_backend_cpu_buffer_type() };
        cpu_overrides[2] = { nullptr, nullptr };
        mparams.tensor_buft_overrides = cpu_overrides;
    }

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_layers = llama_model_n_layer(model);
    const int n_embd = llama_model_n_embd(model);
    std::fprintf(stderr, "[MODEL] n_layers=%d n_embd=%d\n", n_layers, n_embd);

    CaptureState st;
    st.n_layers = n_layers;
    st.n_embd = n_embd;
    st.layer_vecs.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd), 0.0f);
    st.captured_mask.assign(static_cast<size_t>(n_layers), 0);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval = eval_cb;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    std::vector<llama_token> toks(1024);
    for (size_t j = 0; j < jobs.size(); ++j) {
        auto prompts = read_nul_prompts(jobs[j].first);
        const std::string & out_path = jobs[j].second;
        std::ofstream out(out_path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "Failed to open output file: %s\n", out_path.c_str());
            return 1;
        }
        int32_t hdr[3] = {static_cast<int32_t>(prompts.size()), n_layers, n_embd};
        out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));

        for (size_t i = 0; i < prompts.size(); ++i) {
            int32_t n_tok = llama_tokenize(
                vocab,
                prompts[i].c_str(),
                static_cast<int32_t>(prompts[i].size()),
                toks.data(),
                static_cast<int32_t>(toks.size()),
                false,
                true);
            if (n_tok < 0) {
                toks.resize(static_cast<size_t>(-n_tok));
                n_tok = llama_tokenize(
                    vocab,
                    prompts[i].c_str(),
                    static_cast<int32_t>(prompts[i].size()),
                    toks.data(),
                    static_cast<int32_t>(toks.size()),
                    false,
                    true);
            }
            if (n_tok > 512) {
                n_tok = 512;
            }
            std::fill(st.captured_mask.begin(), st.captured_mask.end(), 0);
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_get_one(toks.data(), n_tok);
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "llama_decode failed on job %zu prompt %zu (n_tok=%d)\n", j, i, n_tok);
                return 1;
            }
            out.write(reinterpret_cast<const char *>(st.layer_vecs.data()),
                      static_cast<std::streamsize>(st.layer_vecs.size() * sizeof(float)));
        }
        out.close();
        std::fprintf(stderr, "[JOB %zu/%zu] %s (%zu prompts) DONE\n", j + 1, jobs.size(), out_path.c_str(), prompts.size());
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
