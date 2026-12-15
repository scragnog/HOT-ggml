#!/usr/bin/env python3
"""Float64 PyTorch fixtures for test-gated-delta-net-back (HOT-Step).

Usage: gen-gated-delta-net-back-fixtures.py OUTDIR [--quick | --long]

The reference is the plain recurrence of GGML_OP_GATED_DELTA_NET (scalar gate) in float64,
differentiated by torch autograd, so it shares no derivation with the C kernel. Inputs are
rounded to float32 first, because that is what the F32 kernel sees.

Per head, with S[i][c] (i = key dim, c = value dim), g the log decay:
    Sg = exp(g) * S;  kv[c] = sum_i Sg[i][c] k[i];  d = beta * (v - kv)
    S' = Sg + k (x) d;  o[c] = scale * sum_i S'[i][c] q[i],  scale = 1/sqrt(S_v)
The loss is sum(o * dO), so d(loss)/d(o) = dO.

File layout (little endian): int64 S, H, T, B, then float64 arrays, each flattened C-order:
    q k v [B,T,H,S] | g beta [B,T,H] | s0 [B,H,S(c),S(i)] | dO [B,T,H,S]
    then the references o [B,T,H,S] | dq dk dv [B,T,H,S] | dg dbeta [B,T,H]
"""
import sys, os, struct
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def f32round(a):
    return a.astype(np.float32).astype(np.float64)


def make_case(S, H, T, B, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((B, T, H, S))
    k = rng.standard_normal((B, T, H, S))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)   # the model L2-normalises q and k
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((B, T, H, S))
    # log decay: a spread from near 0 (long memory, the hard case) to strongly decaying
    scale_h = rng.uniform(0.005, 2.0, size=(1, 1, H))
    g = -scale_h * rng.uniform(0.05, 1.0, size=(B, T, H))
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((B, T, H))))
    s0 = 0.3 * rng.standard_normal((B, H, S, S))      # [b, h, c, i]: the kernel's memory layout
    dO = rng.standard_normal((B, T, H, S))
    return [f32round(x) for x in (q, k, v, g, beta, s0, dO)]


def reference(q, k, v, g, beta, s0, dO):
    t = [torch.tensor(x, requires_grad=(i < 5)) for i, x in enumerate((q, k, v, g, beta))]
    tq, tk, tv, tg, tb = t
    B, T, H, S = q.shape
    st = torch.tensor(s0).transpose(2, 3).clone()      # [b, h, i, c]
    scale = 1.0 / S ** 0.5
    outs = []
    for i in range(T):
        sg = torch.exp(tg[:, i])[..., None, None] * st
        kv = torch.einsum('bhic,bhi->bhc', sg, tk[:, i])
        d = tb[:, i][..., None] * (tv[:, i] - kv)
        st = sg + torch.einsum('bhi,bhc->bhic', tk[:, i], d)
        outs.append(torch.einsum('bhic,bhi->bhc', st, tq[:, i]) * scale)
    o = torch.stack(outs, dim=1)
    loss = (o * torch.tensor(dO)).sum()
    loss.backward()
    return [o.detach().numpy()] + [x.grad.numpy() for x in t]


def write(path, S, H, T, B, arrays):
    with open(path, 'wb') as f:
        f.write(struct.pack('<4q', S, H, T, B))
        for a in arrays:
            f.write(np.ascontiguousarray(a, dtype='<f8').tobytes())


def main():
    out = sys.argv[1]
    quick = '--quick' in sys.argv
    long = '--long' in sys.argv   # only the long-scan case: 8192 tokens, a few heads (float64 autograd keeps every state)
    os.makedirs(out, exist_ok=True)
    cases = [(16, 3, 11, 2), (128, 16, 1, 1), (128, 16, 7, 1)] if quick else \
            [(16, 3, 11, 2), (128, 16, 1, 1), (128, 16, 7, 1), (128, 16, 64, 1), (128, 16, 300, 1)]
    if long:
        cases = [(128, 2, 8192, 1)]
    for n, (S, H, T, B) in enumerate(cases):
        inp = make_case(S, H, T, B, 1000 + n)
        ref = reference(*inp)
        # every gradient must be non-zero or the comparison proves nothing
        for name, a in zip(('dq', 'dk', 'dv', 'dg', 'dbeta'), ref[1:]):
            assert np.abs(a).max() > 1e-6, f'{name} is all zero'
        write(os.path.join(out, f'gdnb_S{S}_H{H}_T{T}_B{B}.bin'), S, H, T, B, list(inp) + ref)
        print('wrote', S, H, T, B)


main()
