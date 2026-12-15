// HOT-Step: parity of GGML_OP_GATED_DELTA_NET_BACK (and its autodiff wiring) against float64 fixtures.
//
//   test-gated-delta-net-back FIXTURE_DIR [--backend NAME] [--threads N]
//
// Fixtures come from gen-gated-delta-net-back-fixtures.py (layout documented there). For every
// fixture the test checks, per gradient, the relative L2 error and the max error relative to the
// largest reference entry, for:
//   direct   : ggml_gated_delta_net_back() fed with the fixture's dO
//   autodiff : ggml_build_backward_expand() on sum(attn * dO), beta through a sigmoid
// It also compares the forward attention output with the fixture and checks that two runs, and
// the 1-thread and N-thread runs, are bit-identical. Exit 0 = all within GATE (1e-4).
#include <ggml.h>
#include <ggml-cpu.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#include <filesystem>

static const double GATE = 1e-4;

struct fixture {
    int64_t S, H, T, B;
    std::vector<double> a[13]; // q k v g beta s0 dO | o dq dk dv dg dbeta
};
enum { Q, K, V, G, BETA, S0, DO, O, DQ, DK, DV, DG, DBETA };
static const char * NAMES[13] = { "q", "k", "v", "g", "beta", "s0", "dO", "o", "dq", "dk", "dv", "dg", "dbeta" };

static bool load(const std::string & path, fixture & f) {
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    int64_t hdr[4];
    if (fread(hdr, sizeof(int64_t), 4, fp) != 4) { fclose(fp); return false; }
    f.S = hdr[0]; f.H = hdr[1]; f.T = hdr[2]; f.B = hdr[3];
    const size_t n  = f.S * f.H * f.T * f.B;
    const size_t m  = f.H * f.T * f.B;
    const size_t sz[13] = { n, n, n, m, m, (size_t) (f.S * f.S * f.H * f.B), n, n, n, n, n, m, m };
    for (int i = 0; i < 13; ++i) {
        f.a[i].resize(sz[i]);
        if (fread(f.a[i].data(), sizeof(double), sz[i], fp) != sz[i]) { fclose(fp); return false; }
    }
    fclose(fp);
    return true;
}

// the gate1/T* folders of the Flash LoRA gradient oracle: raw q k v g beta s0 dO (.f32) and
// o dq dk dv dg dbeta (.f64) next to a meta.json; the layouts match the .bin fixtures
static bool load_oracle(const std::string & dir, fixture & f) {
    auto slurp = [](const std::string & path, size_t esz, size_t count, void * dst) {
        FILE * fp = fopen(path.c_str(), "rb");
        if (!fp) return false;
        const bool ok = fread(dst, esz, count, fp) == count;
        fclose(fp);
        return ok;
    };
    std::string meta(4096, '\0');
    FILE * fp = fopen((dir + "/meta.json").c_str(), "rb");
    if (!fp) return false;
    meta.resize(fread(&meta[0], 1, meta.size(), fp));
    fclose(fp);
    auto geti = [&](const char * key) {
        const size_t p = meta.find(std::string("\"") + key + "\":");
        return p == std::string::npos ? (int64_t) 0 : (int64_t) atoll(meta.c_str() + p + strlen(key) + 3);
    };
    f.S = geti("S_v"); f.H = geti("H"); f.T = geti("T"); f.B = 1;
    if (f.S <= 0 || f.H <= 0 || f.T <= 0) return false;
    const size_t n = f.S * f.H * f.T, m = f.H * f.T;
    const size_t sz[13] = { n, n, n, m, m, (size_t) (f.S * f.S * f.H), n, n, n, n, n, m, m };
    const char * files[13] = { "q.f32", "k.f32", "v.f32", "g.f32", "beta.f32", "s0.f32", "dO.f32",
                               "o.f64", "dq.f64", "dk.f64", "dv.f64", "dg.f64", "dbeta.f64" };
    for (int i = 0; i < 13; ++i) {
        f.a[i].resize(sz[i]);
        if (i < 7) {
            std::vector<float> t(sz[i]);
            if (!slurp(dir + "/" + files[i], sizeof(float), sz[i], t.data())) return false;
            f.a[i].assign(t.begin(), t.end());
        } else if (!slurp(dir + "/" + files[i], sizeof(double), sz[i], f.a[i].data())) {
            return false;
        }
    }
    return true;
}

static std::vector<float> f32(const std::vector<double> & d) {
    return std::vector<float>(d.begin(), d.end());
}

static bool g_ok = true;

static void check(const char * what, const char * name, const float * got, const std::vector<double> & ref) {
    double num = 0, den = 0, emax = 0, rmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = (double) got[i] - ref[i];
        num += e * e; den += ref[i] * ref[i];
        emax = std::max(emax, std::fabs(e)); rmax = std::max(rmax, std::fabs(ref[i]));
    }
    const double rel = std::sqrt(num / den), relmax = emax / rmax;
    const bool ok = std::isfinite(rel) && rel <= GATE && relmax <= GATE;
    printf("  %-9s %-6s rel L2 %.3e  max|err|/max|ref| %.3e  %s\n", what, name, rel, relmax, ok ? "ok" : "FAIL");
    g_ok = g_ok && ok;
}

struct run_out {
    std::vector<float> packed; // direct: dq dk dv dg dbeta
    std::vector<float> grads[5], attn;
};

static ggml_backend_t make_backend(const std::string & name, int threads) {
    ggml_backend_t be = name.empty() ? ggml_backend_cpu_init() : ggml_backend_init_by_name(name.c_str(), nullptr);
    if (!be) { fprintf(stderr, "backend init failed\n"); exit(2); }
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, threads);
    return be;
}

static bool backend_supports(const fixture & f, ggml_backend_t be) {
    ggml_init_params ip = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    const int64_t S = f.S, H = f.H, T = f.T, B = f.B;
    auto * q  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * g  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, H, T, B);
    auto * st = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, S, H, B);
    return ggml_backend_supports_op(be, ggml_gated_delta_net_back(ctx.get(), q, q, q, g, g, st, q));
}

// with_forward = false builds only the backward op (the forward kernel has its own limits, e.g. n_seqs on grid Y)
static run_out run_direct(const fixture & f, ggml_backend_t be, bool with_forward = true) {
    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    const int64_t S = f.S, H = f.H, T = f.T, B = f.B;
    auto * q  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * k  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * v  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * g  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, H, T, B);
    auto * be_ = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, H, T, B);
    auto * st = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, S, H, B);
    auto * dO = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * fw = ggml_gated_delta_net(ctx.get(), q, k, v, g, be_, st, 1);
    auto * bk = ggml_gated_delta_net_back(ctx.get(), q, k, v, g, be_, st, dO);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    if (with_forward) ggml_build_forward_expand(gf, fw);
    ggml_build_forward_expand(gf, bk);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    ggml_tensor * ts[7] = { q, k, v, g, be_, st, dO };
    for (int i = 0; i < 7; ++i) {
        auto d = f32(f.a[i]);
        ggml_backend_tensor_set(ts[i], d.data(), 0, ggml_nbytes(ts[i]));
    }
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(2); }
    run_out r;
    r.packed.resize(ggml_nelements(bk));
    ggml_backend_tensor_get(bk, r.packed.data(), 0, ggml_nbytes(bk));
    if (with_forward) {
        r.attn.resize(S * H * T * B);
        ggml_backend_tensor_get(fw, r.attn.data(), 0, r.attn.size() * sizeof(float));
    }
    return r;
}

static run_out run_autodiff(const fixture & f, ggml_backend_t be) {
    const size_t mem = ggml_tensor_overhead() * 256 + 2 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_init_params ip = { mem, nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    const int64_t S = f.S, H = f.H, T = f.T, B = f.B;
    auto * q  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * k  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * v  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    auto * g  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, H, T, B);
    auto * bl = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, H, T, B); // beta logit
    auto * st = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, S, H, B);
    auto * dO = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, S, H, T, B);
    for (auto * p : { q, k, v, g, bl }) ggml_set_param(p);
    auto * beta = ggml_sigmoid(ctx.get(), bl);
    auto * fw   = ggml_gated_delta_net(ctx.get(), q, k, v, g, beta, st, 1);
    auto * attn = ggml_view_4d(ctx.get(), fw, S, H, T, B, sizeof(float) * S, sizeof(float) * S * H, sizeof(float) * S * H * T, 0);
    auto * loss = ggml_sum(ctx.get(), ggml_mul(ctx.get(), attn, dO));
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_cgraph * gb = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, loss);
    ggml_graph_cpy(gf, gb);
    ggml_build_backward_expand(ctx.get(), gb, nullptr);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    ggml_tensor * ts[7] = { q, k, v, g, nullptr, st, dO };
    for (int i : { 0, 1, 2, 3, 5, 6 }) {
        auto d = f32(f.a[i]);
        ggml_backend_tensor_set(ts[i], d.data(), 0, ggml_nbytes(ts[i]));
    }
    std::vector<float> bf(f.a[BETA].size()); // logit = log(b / (1 - b))
    for (size_t i = 0; i < bf.size(); ++i) bf[i] = (float) std::log(f.a[BETA][i] / (1.0 - f.a[BETA][i]));
    ggml_backend_tensor_set(bl, bf.data(), 0, ggml_nbytes(bl));
    ggml_graph_reset(gb);
    if (ggml_backend_graph_compute(be, gb) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(2); }
    run_out r;
    ggml_tensor * ps[5] = { q, k, v, g, bl };
    for (int i = 0; i < 5; ++i) {
        ggml_tensor * gr = ggml_graph_get_grad(gb, ps[i]);
        r.grads[i].resize(ggml_nelements(gr));
        ggml_backend_tensor_get(gr, r.grads[i].data(), 0, ggml_nbytes(gr));
    }
    r.attn.resize(S * H * T * B);
    ggml_backend_tensor_get(fw, r.attn.data(), 0, r.attn.size() * sizeof(float));
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FIXTURE_DIR [--backend NAME] [--threads N]\n", argv[0]); return 2; }
    std::string dir = argv[1], backend;
    int threads = 4;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--backend")) backend = argv[i + 1];
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
    }
    std::vector<std::string> files;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("gdnb_", 0) == 0 && e.path().extension() == ".bin") files.push_back(n);
        if (e.is_directory() && n.size() > 1 && n[0] == 'T' && std::isdigit((unsigned char) n[1])) files.push_back(n);
    }
    if (files.empty()) { fprintf(stderr, "no gdnb_*.bin files or T* folders in %s\n", dir.c_str()); return 2; }
    std::sort(files.begin(), files.end());

    ggml_backend_load_all();
    ggml_backend_t be  = make_backend(backend, threads);
    ggml_backend_t be1 = make_backend(backend, 1);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, threads);
    printf("backend %s, threads %d, gate %.0e\n", ggml_backend_name(be), threads, GATE);

    int ran = 0, skipped = 0;
    for (const auto & fn : files) {
        fixture f;
        const bool ok_load = std::filesystem::is_directory(dir + "/" + fn) ? load_oracle(dir + "/" + fn, f) : load(dir + "/" + fn, f);
        if (!ok_load) { fprintf(stderr, "bad fixture %s\n", fn.c_str()); return 2; }
        if (!backend_supports(f, be)) {
            // the backend itself says no (the CUDA kernel takes S_v a multiple of 32, up to 1024)
            printf("%s: S_v=%lld, backend %s does not support GATED_DELTA_NET_BACK here, skipped\n", fn.c_str(), (long long) f.S, ggml_backend_name(be));
            skipped++;
            continue;
        }
        ran++;
        printf("%s (S_v=%lld H=%lld T=%lld B=%lld)\n", fn.c_str(), (long long) f.S, (long long) f.H, (long long) f.T, (long long) f.B);

        run_out d = run_direct(f, be);
        const size_t n = f.a[DQ].size(), m = f.a[DG].size();
        check("forward", "attn", d.attn.data(), f.a[O]);
        const float * p = d.packed.data();
        check("direct", "dq", p, f.a[DQ]);
        check("direct", "dk", p + n, f.a[DK]);
        check("direct", "dv", p + 2 * n, f.a[DV]);
        check("direct", "dg", p + 3 * n, f.a[DG]);
        check("direct", "dbeta", p + 3 * n + m, f.a[DBETA]);

        run_out d2 = run_direct(f, be);
        run_out d1 = run_direct(f, be1);
        // memcmp, not ==: float equality treats +0 and -0 as the same
        const bool same = d.packed.size() == d2.packed.size() && d.packed.size() == d1.packed.size() &&
                          !memcmp(d.packed.data(), d2.packed.data(), d.packed.size() * sizeof(float)) &&
                          !memcmp(d.packed.data(), d1.packed.data(), d.packed.size() * sizeof(float));
        // FNV-1a over the packed bits: diff this line between two builds of the kernel to compare them bit for bit
        uint64_t hash = 14695981039346656037ull;
        for (float x : d.packed) {
            uint32_t u;
            memcpy(&u, &x, 4);
            for (int s = 0; s < 32; s += 8) hash = (hash ^ ((u >> s) & 0xff)) * 1099511628211ull;
        }
        printf("  bit-identical across 2 runs and 1 vs %d threads: %s, packed hash %016llx\n", threads, same ? "yes" : "NO", (unsigned long long) hash);
        g_ok = g_ok && same;

        if (!ggml_backend_is_cpu(be)) {
            // this backend against the CPU reference kernel
            run_out c = run_direct(f, cpu);
            const std::vector<double> ref(c.packed.begin(), c.packed.end());
            check("vs cpu", "dq", p, std::vector<double>(ref.begin(), ref.begin() + n));
            check("vs cpu", "dk", p + n, std::vector<double>(ref.begin() + n, ref.begin() + 2 * n));
            check("vs cpu", "dv", p + 2 * n, std::vector<double>(ref.begin() + 2 * n, ref.begin() + 3 * n));
            check("vs cpu", "dg", p + 3 * n, std::vector<double>(ref.begin() + 3 * n, ref.begin() + 3 * n + m));
            check("vs cpu", "dbeta", p + 3 * n + m, std::vector<double>(ref.begin() + 3 * n + m, ref.end()));
        }

        run_out a = run_autodiff(f, be);
        check("autodiff", "dq", a.grads[0].data(), f.a[DQ]);
        check("autodiff", "dk", a.grads[1].data(), f.a[DK]);
        check("autodiff", "dv", a.grads[2].data(), f.a[DV]);
        check("autodiff", "dg", a.grads[3].data(), f.a[DG]);
        // beta goes through sigmoid: d logit = dbeta * beta * (1 - beta)
        std::vector<double> dl(m);
        for (size_t i = 0; i < m; ++i) dl[i] = f.a[DBETA][i] * f.a[BETA][i] * (1.0 - f.a[BETA][i]);
        check("autodiff", "dlogit", a.grads[4].data(), dl);
    }
    if (!ggml_backend_is_cpu(be)) {
        // many sequences: (head, sequence) blocks must not depend on the grid's Y limit of 65535
        fixture f;
        f.S = 32; f.H = 1; f.T = 1; f.B = 65536;
        const size_t n = f.S * f.H * f.T * f.B, m = f.H * f.T * f.B;
        const size_t sz[7] = { n, n, n, m, m, (size_t) (f.S * f.S * f.H * f.B), n };
        uint32_t x = 12345;
        for (int i = 0; i < 7; ++i) {
            f.a[i].resize(sz[i]);
            for (auto & e : f.a[i]) {
                x = x * 1664525u + 1013904223u;
                e = ((x >> 8) & 0xffff) / 65536.0 - 0.5;
            }
        }
        for (auto & e : f.a[G]) e = -std::fabs(e);
        for (auto & e : f.a[BETA]) e += 0.5;
        if (backend_supports(f, be)) {
            run_out c = run_direct(f, cpu, false), d = run_direct(f, be, false);
            const std::vector<double> ref(c.packed.begin(), c.packed.end());
            check("many-seq", "packed", d.packed.data(), ref);
        }
        // a scan whose full state tape (4100 x 1 MiB x 16 heads, about 4 GiB) the v1 kernel refused, and whose last
        // 64-token segment is short; q and k are unit vectors, so the state stays bounded
        fixture l;
        l.S = 128; l.H = 16; l.T = 4100; l.B = 1;
        const size_t ln = l.S * l.H * l.T, lm = l.H * l.T;
        const size_t lsz[7] = { ln, ln, ln, lm, lm, (size_t) (l.S * l.S * l.H), ln };
        for (int i = 0; i < 7; ++i) {
            l.a[i].resize(lsz[i]);
            for (auto & e : l.a[i]) {
                x = x * 1664525u + 1013904223u;
                e = ((x >> 8) & 0xffff) / 65536.0 - 0.5;
            }
        }
        for (int i : { Q, K }) {
            for (size_t r = 0; r < lm; ++r) {
                double nrm = 0;
                for (int c = 0; c < l.S; ++c) nrm += l.a[i][r * l.S + c] * l.a[i][r * l.S + c];
                for (int c = 0; c < l.S; ++c) l.a[i][r * l.S + c] /= std::sqrt(nrm);
            }
        }
        for (auto & e : l.a[G]) e = -0.1 * std::fabs(e);
        for (auto & e : l.a[BETA]) e += 0.5;
        if (backend_supports(l, be)) {
            run_out c = run_direct(l, cpu, false), d = run_direct(l, be, false);
            const std::vector<double> ref(c.packed.begin(), c.packed.end());
            check("long-scan", "packed", d.packed.data(), ref);
        } else {
            printf("long-scan: backend does not support the op, FAIL\n");
            g_ok = false;
        }
    }
    if (ran == 0) {
        printf("no fixture ran on %s (%d skipped as unsupported): nothing was tested\n", ggml_backend_name(be), skipped);
        g_ok = false;
    }
    printf("%s\n", g_ok ? "PASS" : "FAIL");
    ggml_backend_free(be);
    ggml_backend_free(be1);
    ggml_backend_free(cpu);
    return g_ok ? 0 : 1;
}
