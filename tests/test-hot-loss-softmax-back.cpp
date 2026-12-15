// HOT-Step: SOFT_MAX_BACK, CROSS_ENTROPY_LOSS and CROSS_ENTROPY_LOSS_BACK on a backend against a
// float64 reference computed here, at the Flash LM trainer's shapes (a 32,770-token head, 512-token
// windows, attention rows) and a few awkward ones.
//
//   test-hot-loss-softmax-back [--backend NAME]
//
// Per case: relative L2 error and max |err| / max |ref| within GATE (1e-4), and two runs
// bit-identical (an FNV-1a hash of the output is printed, to compare builds). Exit 0 = all pass.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const double GATE = 1e-4;
static bool g_ok = true;
static uint32_t g_rng = 12345;

static float urand() {   // [-0.5, 0.5)
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((g_rng >> 8) & 0xffff) / 65536.0f - 0.5f;
}

static void check(const char * what, const std::vector<float> & got, const std::vector<double> & ref) {
    double num = 0, den = 0, emax = 0, rmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = (double) got[i] - ref[i];
        num += e * e; den += ref[i] * ref[i];
        emax = std::max(emax, std::fabs(e)); rmax = std::max(rmax, std::fabs(ref[i]));
    }
    const double rel = std::sqrt(num / den), relmax = emax / rmax;
    const bool ok = std::isfinite(rel) && rel <= GATE && relmax <= GATE;
    printf("  %-44s rel L2 %.3e  max|err|/max|ref| %.3e  %s\n", what, rel, relmax, ok ? "ok" : "FAIL");
    g_ok = g_ok && ok;
}

static uint64_t fnv(const std::vector<float> & v) {
    uint64_t h = 14695981039346656037ull;
    for (float x : v) {
        uint32_t u;
        memcpy(&u, &x, 4);
        for (int s = 0; s < 32; s += 8) h = (h ^ ((u >> s) & 0xff)) * 1099511628211ull;
    }
    return h;
}

enum kind { SMB, CE, CEB };

// Builds the op on fresh tensors, uploads ins (in src order), returns the output.
static std::vector<float> run(ggml_backend_t be, kind k, int64_t nc, int64_t nr, int64_t n2, float scale,
                              const std::vector<std::vector<float>> & ins) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    std::vector<ggml_tensor *> src;
    ggml_tensor * out = nullptr;
    auto mat = [&]() { return ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, nc, nr, n2); };
    if (k == SMB) {
        src = { mat(), mat() };
        out = ggml_soft_max_ext_back(ctx.get(), src[0], src[1], scale, 0.0f);
    } else if (k == CE) {
        src = { mat(), mat() };
        out = ggml_cross_entropy_loss(ctx.get(), src[0], src[1]);
    } else {
        src = { ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1), mat(), mat() };
        out = ggml_cross_entropy_loss_back(ctx.get(), src[0], src[1], src[2]);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (!ggml_backend_supports_op(be, out)) {
        printf("  %s does not support %s\n", ggml_backend_name(be), ggml_op_desc(out));
        g_ok = false;
        return {};
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    for (size_t i = 0; i < src.size(); ++i) {
        ggml_backend_tensor_set(src[i], ins[i].data(), 0, ggml_nbytes(src[i]));
    }
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        exit(2);
    }
    std::vector<float> r(ggml_nelements(out));
    ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
    return r;
}

// logits spread over about [-amp/2, amp/2); labels one-hot (hard) or the top 8 of a random row
// with weights summing to 1 (soft), as the trainer's --soft
static void make_ce(int64_t nc, int64_t rows, float amp, bool soft, std::vector<float> & logits, std::vector<float> & labels,
                    float offset = 0.0f) {
    logits.resize(nc * rows);
    labels.assign(nc * rows, 0.0f);
    for (auto & x : logits) x = offset + amp * urand();
    for (int64_t r = 0; r < rows; ++r) {
        const int ntop = soft ? 8 : 1;
        float wsum = 0;
        std::vector<float> w(ntop);
        for (auto & x : w) { x = soft ? urand() + 0.6f : 1.0f; wsum += x; }
        for (int j = 0; j < ntop; ++j) {
            g_rng = g_rng * 1664525u + 1013904223u;
            labels[r * nc + (g_rng >> 4) % nc] += w[j] / wsum;
        }
    }
}

static void ref_softmax_row(const float * x, int64_t nc, std::vector<double> & p, double & lse) {
    double m = -INFINITY;
    for (int64_t i = 0; i < nc; ++i) m = std::max(m, (double) x[i]);
    double s = 0;
    p.resize(nc);
    for (int64_t i = 0; i < nc; ++i) { p[i] = std::exp((double) x[i] - m); s += p[i]; }
    for (auto & e : p) e /= s;
    lse = m + std::log(s);
}

static void twice(const char * what, ggml_backend_t be, kind k, int64_t nc, int64_t nr, int64_t n2, float scale,
                  const std::vector<std::vector<float>> & ins, const std::vector<double> & ref) {
    std::vector<float> a = run(be, k, nc, nr, n2, scale, ins);
    if (a.empty()) return;
    std::vector<float> b = run(be, k, nc, nr, n2, scale, ins);
    check(what, a, ref);
    const bool same = a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(float));
    printf("  %-44s bit-identical across 2 runs: %s, hash %016llx\n", "", same ? "yes" : "NO", (unsigned long long) fnv(a));
    g_ok = g_ok && same;
}

int main(int argc, char ** argv) {
    std::string name;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--backend")) name = argv[i + 1];
    }
    ggml_backend_load_all();
    ggml_backend_t be = name.empty() ? ggml_backend_init_best() : ggml_backend_init_by_name(name.c_str(), nullptr);
    if (!be) { fprintf(stderr, "backend init failed\n"); return 2; }
    printf("backend %s, gate %.0e\n", ggml_backend_name(be), GATE);

    // SOFT_MAX_BACK: y a softmax row, dy random; attention-shaped (keys, queries, heads)
    struct { int64_t nc, nr, n2; float scale; } smb[] = { { 1024, 512, 4, 1.0f }, { 2560, 17, 3, 0.0883883f }, { 997, 5, 1, 1.0f }, { 7, 300, 2, 1.0f } };
    for (auto & c : smb) {
        const int64_t rows = c.nr * c.n2;
        std::vector<float> dy(c.nc * rows), y(c.nc * rows), lg(c.nc);
        std::vector<double> ref(c.nc * rows), p;
        for (int64_t r = 0; r < rows; ++r) {
            double lse;
            for (auto & x : lg) x = 8.0f * urand();
            ref_softmax_row(lg.data(), c.nc, p, lse);
            double dot = 0;
            for (int64_t i = 0; i < c.nc; ++i) {
                y[r * c.nc + i]  = (float) p[i];
                dy[r * c.nc + i] = urand();
                dot += (double) y[r * c.nc + i] * dy[r * c.nc + i];
            }
            for (int64_t i = 0; i < c.nc; ++i) {
                ref[r * c.nc + i] = c.scale * ((double) dy[r * c.nc + i] - dot) * y[r * c.nc + i];
            }
        }
        char what[128];
        snprintf(what, sizeof(what), "soft_max_back %lldx%lldx%lld scale %g", (long long) c.nc, (long long) c.nr, (long long) c.n2, c.scale);
        twice(what, be, SMB, c.nc, c.nr, c.n2, c.scale, { dy, y }, ref);
    }

    // CROSS_ENTROPY_LOSS(_BACK): the trainer's head (32,768 music tokens + 2 stops) over a window,
    // then logits on a large common offset (the last: two equal logits at 2^24, loss log 2)
    struct { int64_t nc, nr; float amp; bool soft; float grad; float offset; } ce[] = {
        { 32770, 512, 24.0f, false, 1.0f, 0.0f }, { 32770, 512, 24.0f, true, 1.0f, 0.0f }, { 32770, 7, 60.0f, false, 0.7f, 0.0f },
        { 333, 1000, 8.0f, true, 1.0f, 0.0f }, { 5, 3, 4.0f, false, 2.0f, 0.0f },
        { 32770, 16, 24.0f, true, 1.0f, 1.0e6f }, { 1000, 64, 8.0f, false, 1.0f, 16777216.0f }, { 2, 1, 0.0f, false, 1.0f, 16777216.0f } };
    for (auto & c : ce) {
        std::vector<float> logits, labels;
        make_ce(c.nc, c.nr, c.amp, c.soft, logits, labels, c.offset);
        std::vector<double> back(c.nc * c.nr), p;
        double loss = 0;
        for (int64_t r = 0; r < c.nr; ++r) {
            double lse;
            ref_softmax_row(logits.data() + r * c.nc, c.nc, p, lse);
            for (int64_t i = 0; i < c.nc; ++i) {
                const double y = labels[r * c.nc + i];
                loss += y * ((double) logits[r * c.nc + i] - lse);
                back[r * c.nc + i] = (p[i] - y) * c.grad / (double) c.nr;
            }
        }
        char what[128];
        snprintf(what, sizeof(what), "cross_entropy_loss %lldx%lld %s offset %g", (long long) c.nc, (long long) c.nr, c.soft ? "soft" : "hard", c.offset);
        twice(what, be, CE, c.nc, c.nr, 1, 1.0f, { logits, labels }, { -loss / (double) c.nr });
        snprintf(what, sizeof(what), "cross_entropy_loss_back %lldx%lld %s grad %g", (long long) c.nc, (long long) c.nr, c.soft ? "soft" : "hard", c.grad);
        twice(what, be, CEB, c.nc, c.nr, 1, 1.0f, { { c.grad }, logits, labels }, back);
    }

    printf("%s\n", g_ok ? "PASS" : "FAIL");
    ggml_backend_free(be);
    return g_ok ? 0 : 1;
}
