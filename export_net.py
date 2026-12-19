"""Export a trained float ternary net to the integer files that ternary.c reads,
and mirror the C forward pass in numpy so we can prove the two agree.

C net (net_predict): conv2d_apply -> relu -> linear_apply -> argmax, all int32.
    conv:   per filter, (dot(b1)+dot(b2)) >> 1 on RAW 0..255 pixels, then y = x*scale + shift
    linear: (dot(b1)+dot(b2)) >> 1 + bias

Float net (train.py) sees pixels/255, so the BatchNorm has to be folded:
    y_float = g/sd * (conv_int/255 - mean) + beta
    y_int   = S * y_float   ->   scale = S*g/(sd*255),  shift = S*(beta - g*mean/sd)
S is a power of two, as large as the int32 worst case allows.
"""
import gzip
import os
import struct

import numpy as np

INT32_MAX = 2**31 - 1


def load_idx(path):
    """Read an MNIST IDX file (.gz or raw) into a numpy uint8 array."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist(folder):
    def pick(name):
        for cand in (name, name + ".gz"):
            p = os.path.join(folder, cand)
            if os.path.exists(p):
                return load_idx(p)
        raise FileNotFoundError(os.path.join(folder, name))
    return (pick("train-images-idx3-ubyte"), pick("train-labels-idx1-ubyte"),
            pick("t10k-images-idx3-ubyte"), pick("t10k-labels-idx1-ubyte"))


def fold_bn(conv_b1, conv_b2, gamma, beta, mean, var, eps, fc_b1, fc_b2, fc_bias,
            max_p=20, act=0):
    """Pick S = 2^p and build the integer scale/shift/bias. Returns a dict."""
    F = conv_b1.shape[0]
    in_feat = fc_b1.shape[1]
    out_map = in_feat // F
    w_conv = (conv_b1.astype(np.int64) + conv_b2) // 2          # F,Cin,K,K in {-1,0,1}
    A = 255 * np.abs(w_conv).reshape(F, -1).sum(axis=1)          # max |conv_int| per filter
    sd = np.sqrt(var + eps)
    sc_f = gamma / (sd * 255.0)
    sh_f = beta - gamma * mean / sd
    w_fc = (fc_b1.astype(np.int64) + fc_b2) // 2                 # out,in
    ch_of_in = np.arange(in_feat) // out_map

    for p in range(max_p, -1, -1):
        S = 2.0 ** p
        scale = np.rint(S * sc_f).astype(np.int64)
        shift = np.rint(S * sh_f).astype(np.int64)
        # act=1 (sign): the linear layer sees +-1, not S*y, so its bias lives in plain integer units
        bias = np.rint(fc_bias).astype(np.int64) if act else np.rint(S * fc_bias).astype(np.int64)
        maxy = np.abs(scale) * A + np.abs(shift)                 # worst |y| per filter
        # C does (binary_dot(b1) + binary_dot(b2)) >> 1 in int32, so three things must fit:
        #  - one plane alone: a +-1 plane has no zeros, so worst case is sum of ALL |y|
        #  - the two planes added: that is 2 * (ternary dot), before the >>1
        #  - the final score: ternary dot + bias
        ytot = np.ones(in_feat, dtype=np.int64) if act else maxy[ch_of_in]
        single = int(ytot.sum())
        tern = (np.abs(w_fc) * ytot[None, :]).sum(axis=1)
        worst = max(single, int(2 * tern.max()), int((tern + np.abs(bias)).max()))
        if worst <= INT32_MAX and np.abs(scale).max() <= INT32_MAX:
            return dict(p=p, S=S, scale=scale.astype(np.int32), shift=shift.astype(np.int32),
                        bias=bias.astype(np.int32), worst=worst)
    raise ValueError("no safe scale: int32 would overflow even at S=1")


def write_files(out_dir, conv_b1, conv_b2, folded, fc_b1, fc_b2, F, K, in_feat, classes, act=0):
    os.makedirs(out_dir, exist_ok=True)

    def w(name, arr, dt):
        np.ascontiguousarray(arr, dtype=dt).tofile(os.path.join(out_dir, name))

    w("conv_b1.bin", conv_b1, np.int8)        # F,Cin,K,K row-major == C's (f*Cin+ci)*K*K + di*K + dr
    w("conv_b2.bin", conv_b2, np.int8)
    w("conv_scale.bin", folded["scale"], "<i4")
    w("conv_shift.bin", folded["shift"], "<i4")
    w("fc_b1.bin", fc_b1, np.int8)            # out,in row-major == C's i*in + j
    w("fc_b2.bin", fc_b2, np.int8)
    w("fc_bias.bin", folded["bias"], "<i4")
    with open(os.path.join(out_dir, "meta.txt"), "w") as f:
        f.write(f"{F} {K} {in_feat} {classes} {folded['p']} {act}\n")   # F K in out log2(S) act(0=relu,1=sign)


def export(out_dir, conv_b1, conv_b2, gamma, beta, mean, var, eps, fc_b1, fc_b2, fc_bias, act=0):
    """All inputs are numpy. b1/b2 are +-1 int8. Returns the folded dict (and writes files)."""
    for a in (conv_b1, conv_b2, fc_b1, fc_b2):
        assert set(np.unique(a)) <= {-1, 1}, "planes must be +-1"
    F, Cin, K, _ = conv_b1.shape
    assert Cin == 1
    classes, in_feat = fc_b1.shape
    folded = fold_bn(conv_b1, conv_b2, gamma.astype(np.float64), beta.astype(np.float64),
                     mean.astype(np.float64), var.astype(np.float64), float(eps),
                     fc_b1, fc_b2, fc_bias.astype(np.float64), act=act)
    write_files(out_dir, conv_b1, conv_b2, folded, fc_b1, fc_b2, F, K, in_feat, classes, act)
    return folded


def read_weights(out_dir):
    """Read the exported files back (what C will see)."""
    vals = list(map(int, open(os.path.join(out_dir, "meta.txt")).read().split()))
    F, K, in_feat, classes, p = vals[:5]
    act = vals[5] if len(vals) > 5 else 0
    r8 = lambda n: np.fromfile(os.path.join(out_dir, n), dtype=np.int8)
    r32 = lambda n: np.fromfile(os.path.join(out_dir, n), dtype="<i4")
    return dict(F=F, K=K, in_feat=in_feat, classes=classes, p=p, act=act,
                conv_b1=r8("conv_b1.bin").reshape(F, 1, K, K), conv_b2=r8("conv_b2.bin").reshape(F, 1, K, K),
                scale=r32("conv_scale.bin"), shift=r32("conv_shift.bin"),
                fc_b1=r8("fc_b1.bin").reshape(classes, in_feat), fc_b2=r8("fc_b2.bin").reshape(classes, in_feat),
                bias=r32("fc_bias.bin"))


def int_scores(imgs, W, chunk=500):
    """Bit-exact numpy mirror of net_predict. imgs: (N,28,28) uint8. Returns int64 (N,classes).
    Asserts every intermediate fits int32 (what C would silently wrap)."""
    F, K = W["F"], W["K"]
    N, H, Wd = imgs.shape
    oh, ow = H - K + 1, Wd - K + 1
    assert F * oh * ow == W["in_feat"], "fc.in must equal F*out_H*out_W"
    b1 = W["conv_b1"].reshape(F, -1).astype(np.float64).T          # K*K, F
    b2 = W["conv_b2"].reshape(F, -1).astype(np.float64).T
    f1 = W["fc_b1"].astype(np.float64).T                           # in, classes
    f2 = W["fc_b2"].astype(np.float64).T
    out = np.zeros((N, W["classes"]), dtype=np.int64)
    for s in range(0, N, chunk):
        x = imgs[s:s + chunk].astype(np.float64)
        n = x.shape[0]
        win = np.lib.stride_tricks.sliding_window_view(x, (K, K), axis=(1, 2))   # n,oh,ow,K,K
        win = win.reshape(n * oh * ow, K * K)
        d1 = np.rint(win @ b1).astype(np.int64)
        d2 = np.rint(win @ b2).astype(np.int64)
        conv = (d1 + d2) >> 1                                       # n*oh*ow, F
        conv = conv.reshape(n, oh * ow, F).transpose(0, 2, 1)       # n, F, oh*ow  (CHW order)
        y = conv * W["scale"].astype(np.int64)[None, :, None] + W["shift"].astype(np.int64)[None, :, None]
        assert np.abs(y).max() <= INT32_MAX, "BN output overflows int32"
        y = (np.where(y >= 0, 1, -1) if W["act"] else np.maximum(y, 0)).reshape(n, -1)
        # exact in float64 as long as |sums| < 2^53; the int32 check below is the real guard
        s1 = np.rint(y.astype(np.float64) @ f1).astype(np.int64)
        s2 = np.rint(y.astype(np.float64) @ f2).astype(np.int64)
        assert max(np.abs(s1).max(), np.abs(s2).max(), np.abs(s1 + s2).max()) <= INT32_MAX, \
            "linear dot overflows int32"
        sc = ((s1 + s2) >> 1) + W["bias"].astype(np.int64)[None, :]
        assert np.abs(sc).max() <= INT32_MAX, "scores overflow int32"
        out[s:s + n] = sc
    return out


def argmax_first(scores):
    """argmax with ties to the lowest index, like C's argmax (np.argmax already does this)."""
    return np.argmax(scores, axis=1)
