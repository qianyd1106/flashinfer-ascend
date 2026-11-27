"""Independent CPU oracle, deterministic samples and tolerances for norm.mega_mhc.

The oracle is a self-contained port of the OpsGen spec.yaml python_block formula
(CPU float64, exact device input values). BF16 quantization points use the same
frexp-based RNE rounding as the reference implementation, so h and y are exact
BF16 values before the final cast.
"""


def _bf16_rne(torch, value):
    """Round an FP64 tensor to BF16 with round-to-nearest-even; return FP64."""
    mantissa, exponent = torch.frexp(value)
    return torch.ldexp(torch.round(mantissa * 256.0) / 256.0, exponent)


def golden(torch, xSrc, residual, post, comb, hcFn, hcScale, hcBase, *,
           hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6):
    x = xSrc.to(torch.float64)
    r = residual.to(torch.float64)
    p = post.to(torch.float64)
    c = comb.to(torch.float64)
    fn = hcFn.to(torch.float64)
    gamma = hcScale.to(torch.float64)
    beta = hcBase.to(torch.float64)

    b, s, d = x.shape
    hc = int(r.shape[-2])
    if hc != int(hc_mult) or hc < 1:
        raise ValueError("residual hc axis must equal hc_mult")
    t = b * s
    xs = x.reshape(t, d)
    rs = r.reshape(t, hc, d)
    ps = p.reshape(t, hc)
    cs = c.reshape(t, hc, hc)

    # stage 1: hc_post, then the BF16 quantization point consumed by hc_pre
    h32 = ps[:, :, None] * xs[:, None, :] + torch.matmul(cs.transpose(1, 2), rs)
    h_q = _bf16_rne(torch, h32)

    # stage 2: hc_pre on the BF16-quantized h
    flat = h_q.reshape(t, hc * d)
    rstd = 1.0 / torch.sqrt(torch.mean(flat * flat, dim=-1, keepdim=True) + norm_eps)
    mix = torch.matmul(flat, fn.transpose(0, 1)) * rstd
    u = mix[:, 0:hc]
    v = mix[:, hc:2 * hc]
    g = mix[:, 2 * hc:2 * hc + hc * hc].reshape(t, hc, hc)

    pre = 1.0 / (1.0 + torch.exp(-(u * gamma[0] + beta[0:hc]))) + hc_eps
    post32 = 2.0 / (1.0 + torch.exp(-(v * gamma[1] + beta[hc:2 * hc])))
    cc = g * gamma[2] + beta[2 * hc:2 * hc + hc * hc].reshape(hc, hc)
    cmax = cc.max(dim=-1, keepdim=True).values
    cexp = torch.exp(cc - cmax)
    chat = cexp / cexp.sum(dim=-1, keepdim=True) + hc_eps

    # Sinkhorn: initial column normalization, then (row -> column) x (N-1)
    sk = chat / (chat.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(int(hc_sinkhorn_iters) - 1):
        sk = sk / (sk.sum(dim=-1, keepdim=True) + hc_eps)   # row normalize (axis=-1)
        sk = sk / (sk.sum(dim=-2, keepdim=True) + hc_eps)   # column normalize (axis=-2)

    y32 = (pre[:, :, None] * h_q.reshape(t, hc, d)).sum(dim=1)
    y_q = _bf16_rne(torch, y32)

    h = h_q.to(torch.bfloat16).reshape(residual.shape)
    y = y_q.to(torch.bfloat16).reshape(xSrc.shape)
    post_out = post32.to(torch.float32).reshape(post.shape)
    comb_out = sk.to(torch.float32).reshape(comb.shape)
    return h, y, post_out, comb_out


def sample(torch, torch_npu, *, b=2, s=3, d=8, hc_sinkhorn_iters=20,
           hc_eps=1e-6, norm_eps=1e-6, seed=20261127):
    """Deterministic small shapes covering both A/B tiling paths (k % 32)."""
    hc = 4
    rng = torch.Generator().manual_seed(seed + b * 131 + s * 17 + d)
    x = torch.randn((b, s, d), generator=rng, dtype=torch.float32).to(torch.bfloat16)
    residual = torch.randn((b, s, hc, d), generator=rng, dtype=torch.float32).to(torch.bfloat16)
    post = torch.rand((b, s, hc), generator=rng, dtype=torch.float32) * 0.5 + 0.5
    comb = torch.rand((b, s, hc, hc), generator=rng, dtype=torch.float32) * 0.2 + 0.05
    hc_fn = torch.randn((24, hc * d), generator=rng, dtype=torch.float32) * 0.1
    hc_scale = torch.tensor((0.75, 1.25, 0.5), dtype=torch.float32)
    hc_base = torch.randn((24,), generator=rng, dtype=torch.float32) * 0.25

    options = dict(hc_mult=hc, hc_sinkhorn_iters=hc_sinkhorn_iters,
                   hc_eps=hc_eps, norm_eps=norm_eps)
    expected = golden(torch, x, residual, post, comb, hc_fn, hc_scale, hc_base, **options)
    args = (x.npu(), residual.npu(), post.npu(), comb.npu(),
            hc_fn.npu(), hc_scale.npu(), hc_base.npu())
    return args, options, expected


# k = 4*d covers both stage A/B paths: fast (k % 32 == 0) and FP32 staging.
CASE_PARAMETERS = (
    dict(b=2, s=3, d=8, hc_sinkhorn_iters=20),
    dict(b=1, s=1, d=1, hc_sinkhorn_iters=1),
    dict(b=1, s=5, d=7, hc_sinkhorn_iters=20),
    dict(b=3, s=2, d=16, hc_sinkhorn_iters=21),
    dict(b=1, s=9, d=4, hc_sinkhorn_iters=1, hc_eps=1e-5, norm_eps=1e-5),
    dict(b=2, s=2, d=32, hc_sinkhorn_iters=50),
)

# One (atol, rtol) pair per output, from spec.yaml numerical_tolerance:
#   BF16 h/y: atol = rtol = 2^-6; FP32 postOut/combOut: atol = 2^-16, rtol = 2^-10.
# The source spec additionally gates matched_ratio (0.99 BF16 / 0.98 FP32) and
# max_abs_error; the shared case contract only carries (atol, rtol), so those
# two source gates are not encoded here.
TOLERANCES = (
    (1.5625e-02, 1.5625e-02),
    (1.5625e-02, 1.5625e-02),
    (1.52587890625e-05, 9.765625e-04),
    (1.52587890625e-05, 9.765625e-04),
)
