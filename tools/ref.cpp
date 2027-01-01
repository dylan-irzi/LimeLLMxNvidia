// Mide llama.cpp igual que limellm --bench y escribe lo que genera: ref modelo ctx n_gen ids.txt repeticiones
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <algorithm>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    llama_log_set([](ggml_log_level l, const char* t, void*) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 99;
    auto* m = llama_model_load_from_file(v[1], mp);
    if (!m) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = atoi(v[2]); cp.n_batch = 2048; cp.n_ubatch = getenv("UB") ? atoi(getenv("UB")) : 512; cp.n_threads = cp.n_threads_batch = 4; cp.no_perf = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; cp.swa_full = false;
    auto* x = llama_init_from_model(m, cp);
    if (!x) return 2;
    std::vector<llama_token> ids; { std::ifstream f(v[4]); int i; while (f >> i) ids.push_back(i); }
    const int gen = atoi(v[3]), nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    for (int r = 0; r <= atoi(v[5]); ++r) {
        llama_memory_clear(llama_get_memory(x), true);
        auto pick = [&] { const float* l = llama_get_logits_ith(x, -1); return (llama_token)(std::max_element(l, l + nv) - l); };
        double t = now();
        for (size_t i = 0; i < ids.size(); i += cp.n_batch) if (llama_decode(x, llama_batch_get_one(ids.data() + i, std::min<size_t>(cp.n_batch, ids.size() - i)))) return 3;
        llama_token id = pick();
        if (getenv("DUMP")) { FILE* f = fopen(getenv("DUMP"), "wb"); fwrite(llama_get_logits_ith(x, -1), 4, nv, f); fclose(f); _Exit(0); }
        double a = now() - t; t = now();
        std::vector<llama_token> out{id};
        for (int i = 0; i < gen; ++i) { if (llama_decode(x, llama_batch_get_one(&id, 1))) return 4; id = pick(); out.push_back(id); }
        double b = now() - t;
        if (r) printf("pp %zu: %.1f t/s, tg %d: %.1f t/s\n", ids.size(), ids.size() / a, gen, gen / b);
        if (r == atoi(v[5])) { printf("["); for (size_t i = 0; i < out.size(); ++i) printf(i ? ",%d" : "%d", out[i]); printf("]\n"); }
    }
    fflush(stdout); _Exit(0);
}
