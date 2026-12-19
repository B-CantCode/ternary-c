"""Train the ternary CNN that ternary.c runs, then export it.

Net (exactly what net_predict does):  conv(1->F, KxK) -> BN -> ReLU -> flatten -> linear(F*26*26 -> 10)

Two-plane ternary weights (STTN style): every weight is built from two +-1 planes,
    w = (b1 + b2) / 2   in {-1, 0, +1}      (0 happens when the two planes disagree)
Each plane keeps a real "latent" value v in [-1, 1]; forward uses sign(v),
backward uses the hardtanh surrogate (gradient passes where |v| <= 1, no tanh annealing needed).

Run:   python train.py --data data/mnist --out weights --epochs 8
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from export_net import export, int_scores, load_mnist, read_weights


def hard_sign(v):
    """+1 if v >= 0 else -1 (this is what the exported net uses)."""
    return torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))


class SignSurrogate(torch.autograd.Function):
    """forward: hard_sign(v).  backward: a surrogate gradient, chosen by `mode`:
         hardtanh  gradient 1 where |v| <= 1, else 0
         tanh      gradient beta*(1 - tanh(beta*v)^2); beta is annealed upward during training
         ste       gradient 1 everywhere (plain straight-through); latents are NOT clamped.
                   (With the [-1,1] clamp the hardtanh gate is always on, so hardtanh+clamp == plain STE+clamp.)"""

    @staticmethod
    def forward(ctx, v, mode, beta):
        ctx.save_for_backward(v)
        ctx.mode, ctx.beta = mode, beta
        return hard_sign(v)

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        if ctx.mode == "hardtanh":
            gate = (v.abs() <= 1).to(g.dtype)
        elif ctx.mode == "tanh":
            t = torch.tanh(ctx.beta * v)
            gate = ctx.beta * (1 - t * t)
        else:
            gate = torch.ones_like(g)
        return g * gate, None, None


class TernaryNet(nn.Module):
    def __init__(self, F=8, K=3, side=28, classes=10, mode="hardtanh", planes=2, act="relu"):
        super().__init__()
        self.F, self.K, self.classes = F, K, classes
        self.mode, self.planes, self.beta, self.act = mode, planes, 1.0, act
        out = side - K + 1
        self.in_feat = F * out * out
        self.c1 = nn.Parameter(torch.empty(F, 1, K, K).uniform_(-0.5, 0.5))
        self.c2 = nn.Parameter(torch.empty(F, 1, K, K).uniform_(-0.5, 0.5))
        self.bn = nn.BatchNorm2d(F)
        self.l1 = nn.Parameter(torch.empty(classes, self.in_feat).uniform_(-0.5, 0.5))
        self.l2 = nn.Parameter(torch.empty(classes, self.in_feat).uniform_(-0.5, 0.5))
        self.bias = nn.Parameter(torch.zeros(classes))
        # training-only temperature: positive, so it never changes argmax (C does not need it)
        self.log_alpha = nn.Parameter(torch.tensor(-3.0))

    def q(self, v):
        return SignSurrogate.apply(v, self.mode, self.beta)

    def weight(self, v1, v2):
        """two planes: (b1+b2)/2 in {-1,0,1}.  one plane: plain binary +-1 (ablation)."""
        if self.planes == 1:
            return self.q(v1)
        return (self.q(v1) + self.q(v2)) / 2

    def forward(self, x):                      # x: (N,1,28,28) in 0..1
        h = Fn.conv2d(x, self.weight(self.c1, self.c2))
        h = self.bn(h)
        if self.act == "sign":                 # +-1 activations (what XNOR+popcount needs)
            h = SignSurrogate.apply(h, "hardtanh", 1.0)
            b = self.bias + (self.bias.round() - self.bias).detach()   # integer bias, straight-through
        else:
            h = Fn.relu(h)
            b = self.bias
        h = h.flatten(1)
        s = Fn.linear(h, self.weight(self.l1, self.l2)) + b
        return s * self.log_alpha.exp()

    @torch.no_grad()
    def clamp_latents(self):
        for p in (self.c1, self.c2, self.l1, self.l2):
            p.clamp_(-1, 1)

    @torch.no_grad()
    def zero_fracs(self):
        if self.planes == 1:
            return 0.0, 0.0
        zc = (hard_sign(self.c1) != hard_sign(self.c2)).float().mean().item()
        zl = (hard_sign(self.l1) != hard_sign(self.l2)).float().mean().item()
        return zc, zl


def to_batch(xu8, idx, dev):
    return xu8[idx].to(dev).float().div_(255).unsqueeze(1)


@torch.no_grad()
def evaluate(model, xu8, y, dev, bs=2000):
    model.eval()
    preds = []
    for s in range(0, len(y), bs):
        idx = torch.arange(s, min(s + bs, len(y)))
        preds.append(model(to_batch(xu8, idx, dev)).argmax(1).cpu())
    p = torch.cat(preds)
    acc = (p == y).float().mean().item()
    per_class = [((p == y) & (y == c)).sum().item() / max((y == c).sum().item(), 1) for c in range(10)]
    return acc, per_class, p.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mnist")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--filters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--surrogate", choices=["hardtanh", "tanh", "ste"], default="hardtanh")
    ap.add_argument("--act", choices=["relu", "sign"], default="relu", help="sign = +-1 activations (XNOR-able)")
    ap.add_argument("--planes", type=int, choices=[1, 2], default=2, help="2 = ternary (b1+b2)/2, 1 = binary ablation")
    ap.add_argument("--beta_end", type=float, default=10.0, help="tanh only: beta goes linearly 1 -> beta_end")
    ap.add_argument("--train_limit", type=int, default=0, help="debug: use only this many training images")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xtr, ytr, xte, yte = load_mnist(a.data)
    if a.train_limit:
        xtr, ytr = xtr[:a.train_limit], ytr[:a.train_limit]
    Xtr, Ytr = torch.from_numpy(xtr.copy()), torch.from_numpy(ytr.copy()).long()
    Xte, Yte = torch.from_numpy(xte.copy()), torch.from_numpy(yte.copy()).long()
    print(f"device={dev}  train={len(Ytr)}  test={len(Yte)}  surrogate={a.surrogate}  planes={a.planes}  act={a.act}")

    model = TernaryNet(F=a.filters, mode=a.surrogate, planes=a.planes, act=a.act).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    steps = a.epochs * ((len(Ytr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)

    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "train_acc", "test_acc", "zero_conv", "zero_fc"]
                               + [f"acc_digit{c}" for c in range(10)])

    t0 = time.time()
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Ytr))
        tot_loss, tot_ok = 0.0, 0
        for s in range(0, len(perm), a.bs):
            idx = perm[s:s + a.bs]
            x, y = to_batch(Xtr, idx, dev), Ytr[idx].to(dev)
            out = model(x)
            loss = Fn.cross_entropy(out, y)
            if a.surrogate == "tanh":
                model.beta = 1.0 + (a.beta_end - 1.0) * step / max(steps - 1, 1)
            step += 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if a.surrogate != "ste":      # with the clamp, hardtanh == plain STE, so plain STE runs unclamped
                model.clamp_latents()
            tot_loss += loss.item() * len(idx)
            tot_ok += (out.argmax(1) == y).sum().item()
        te_acc, per_class, _ = evaluate(model, Xte, Yte, dev)
        zc, zl = model.zero_fracs()
        print(f"ep {ep:2d}  loss {tot_loss/len(Ytr):.4f}  train {tot_ok/len(Ytr):.4f}  test {te_acc:.4f}  "
              f"zeros conv {zc:.3f} fc {zl:.3f}  worst digit {min(per_class):.3f}  ({time.time()-t0:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{tot_loss/len(Ytr):.5f}", f"{tot_ok/len(Ytr):.5f}", f"{te_acc:.5f}",
                                    f"{zc:.4f}", f"{zl:.4f}"] + [f"{v:.4f}" for v in per_class])

    # ---- export to the files ternary.c reads -------------------------------------------------
    model.eval().cpu()
    sgn = lambda p: hard_sign(p.detach()).numpy().astype(np.int8)
    c2 = model.c1 if a.planes == 1 else model.c2
    l2 = model.l1 if a.planes == 1 else model.l2
    folded = export(a.out, sgn(model.c1), sgn(c2),
                    model.bn.weight.detach().numpy(), model.bn.bias.detach().numpy(),
                    model.bn.running_mean.numpy(), model.bn.running_var.numpy(), model.bn.eps,
                    sgn(model.l1), sgn(l2), model.bias.detach().numpy(), act=1 if a.act == "sign" else 0)
    print(f"exported to {a.out}/  S=2^{folded['p']}  worst-case int32 use {folded['worst']/2**31:.1%}")

    # ---- does the integer net (what C will compute) agree with the float net? ----------------
    W = read_weights(a.out)
    sc = int_scores(xte, W)
    int_pred = sc.argmax(1)
    te_acc, per_class, float_pred = evaluate(model, Xte, Yte, "cpu")
    int_acc = float((int_pred == yte).mean())
    agree = float((int_pred == float_pred).mean())
    res = dict(act=a.act, surrogate=a.surrogate, planes=a.planes, filters=a.filters, epochs=a.epochs, float_test_acc=te_acc, int_test_acc=int_acc, float_int_agreement=agree,
               disagreements=int((int_pred != float_pred).sum()), log2_S=folded["p"],
               zero_conv=model.zero_fracs()[0], zero_fc=model.zero_fracs()[1],
               per_digit_float=per_class,
               per_digit_int=[float(((int_pred == yte) & (yte == c)).sum() / (yte == c).sum()) for c in range(10)])
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    np.asarray(sc, dtype="<i4").tofile(os.path.join(a.out, "py_scores_test.bin"))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_digit")}, indent=2))


if __name__ == "__main__":
    main()
