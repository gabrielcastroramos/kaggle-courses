# Code that produced the winning runs of Casagrande 2026B (nanoGPT).
# Run in a single Kaggle notebook cell (GPU). Run final_cell.py afterwards, in the same session.
import os, gc, math, csv, random, warnings, urllib.request, traceback
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import torch
import torch.nn as nn
from torch.nn import functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

FORCE_MODE = None
END_UTC = datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)
TEST_MIN = 3.0
EVAL_ITERS, EVAL_BATCH = 60, 128
SEED0 = 1337
MAX_RUN_S = 60
TPS_OK = 107_754
TPS_ZONE = 100_000
TOK_FLOOR = 1_000_000
PRIOR, SIGMA, K0, CHILD_DROP = 91.97, 0.09, 2.0, 0.02
N_CHARS = 371_449
URL = ("https://dn760101.eu.archive.org/0/items/ALaCostaLuisA.Martinez/"
       "A%20la%20Costa%2C%20Luis%20A.%20Martinez_djvu.txt")
LOG6 = Path("sweep6_log.csv")

MODE = FORCE_MODE or ("teste" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive" else "noite")
assert torch.cuda.is_available(), "GPU desligada: Session options > Accelerator > GPU T4"
device = "cuda"
GPU_NAME = torch.cuda.get_device_name(0)
BUDGET_S = (END_UTC - datetime.now(timezone.utc)).total_seconds() if MODE == "noite" else TEST_MIN * 60
print(f"modo: {MODE.upper()} | orcamento: {BUDGET_S / 60:.0f} min | GPU: {GPU_NAME} | torch {torch.__version__}",
      flush=True)
if MODE == "noite" and BUDGET_S < 600:
    print("AVISO: orcamento menor que 10 min (END_UTC no passado?)", flush=True)


def load_text():
    try:
        urllib.request.urlretrieve(URL, "alacosta.txt")
        t = Path("alacosta.txt").read_text(encoding="utf-8")
        if len(t) == N_CHARS:
            return t
        print("download com tamanho inesperado:", len(t), flush=True)
    except Exception as e:
        print("download falhou:", e, flush=True)
    for root, _, files in os.walk("/kaggle/input"):
        for name in files:
            if name.endswith(".txt"):
                try:
                    t = Path(root, name).read_text(encoding="utf-8")
                except Exception:
                    continue
                if len(t) == N_CHARS:
                    print("texto lido de", os.path.join(root, name), flush=True)
                    return t
    raise RuntimeError("texto nao encontrado: ligue a Internet em Session options")


text = load_text()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
n_split = int(0.9 * len(data))
train_data, val_data = data[:n_split], data[n_split:]
assert len(text) == N_CHARS and vocab_size == 87, (len(text), vocab_size)
AR = torch.arange(4096, device=device)


def get_batch(src, B, T):
    ix = torch.randint(len(src) - T - 1, (B,), device=device)
    idx = ix[:, None] + AR[:T]
    return src[idx], src[idx + 1]


class EpochSampler:
    def __init__(self, src, B, T):
        self.src, self.B, self.T = src, B, T
        self.n = (len(src) - 1 - T) // T
        self._reset()

    def _reset(self):
        self.perm = torch.randperm(self.n, device=self.src.device)
        self.off = int(torch.randint(0, self.T, (1,)).item())
        self.i = 0

    def next(self):
        if self.i + self.B > self.n:
            self._reset()
        ix = self.perm[self.i:self.i + self.B] * self.T + self.off
        self.i += self.B
        idx = ix[:, None] + AR[:self.T]
        return self.src[idx], self.src[idx + 1]


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


def rope_cache(T, hd, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos()[None, :, None, None, :], f.sin()[None, :, None, None, :]


def rope2(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1)


class Block3(nn.Module):
    def __init__(self, c):
        super().__init__()
        C, H = c["n_embd"], c["n_head"]
        self.H, self.hd, self.p = H, C // H, c["dropout"]
        Norm = RMSNorm if c["norm"] == "rms" else nn.LayerNorm
        b = c["bias"]
        self.ln1, self.ln2 = Norm(C), Norm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=b)
        self.act = c["act"]
        hid = c["ff_mult"] * C
        self.fc = nn.Linear(C, hid, bias=b)
        self.fc2 = nn.Linear(hid, C, bias=b)
        self.qknorm = bool(c["qknorm"])
        self.scale = float(c["qks"]) / math.sqrt(self.hd)
        self.drop = nn.Dropout(c["dropout"])

    def forward(self, x, rc):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.H, self.hd)
        qk, v = qkv[:, :, :2], qkv[:, :, 2]
        if self.qknorm:
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6)
        if rc is not None:
            qk = rope2(qk, rc[0][:, :T], rc[1][:, :T])
        qk = qk.to(v.dtype)
        q, k = qk[:, :, 0].transpose(1, 2), qk[:, :, 1].transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2), is_causal=True, dropout_p=self.p if self.training else 0.0,
            scale=self.scale,
        )
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        h = self.fc(self.ln2(x))
        h = F.relu(h).square() if self.act == "relu2" else F.gelu(h)
        return x + self.drop(self.fc2(h))


def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


class GPT3(nn.Module):
    def __init__(self, c):
        super().__init__()
        C, L, T = c["n_embd"], c["n_layer"], c["block_size"]
        self.tok = nn.Embedding(vocab_size, C)
        self.pos = nn.Embedding(T, C) if c["pos"] == "learned" else None
        self.big, self.big_out = None, None
        if c["bigram"]:
            d = int(c["bigram"])
            self.big = nn.Embedding((vocab_size + 1) * vocab_size, d)
            if d != C:
                self.big_out = nn.Linear(d, C, bias=False)
        self.drop = nn.Dropout(c["dropout"])
        self.blocks = nn.ModuleList([Block3(c) for _ in range(L)])
        Norm = RMSNorm if c["norm"] == "rms" else nn.LayerNorm
        self.ln_f = Norm(C)
        self.head = nn.Linear(C, vocab_size, bias=False)
        if c["tie"]:
            self.head.weight = self.tok.weight
        self.softcap = float(c["softcap"])
        self.apply(init_weights)
        for name, p in self.named_parameters():
            if name.endswith(".proj.weight") or name.endswith(".fc2.weight"):
                if c["zinit"]:
                    nn.init.zeros_(p)
                else:
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * L))
        if self.pos is None:
            cos, sin = rope_cache(T, C // c["n_head"])
            self.register_buffer("rc_cos", cos, persistent=False)
            self.register_buffer("rc_sin", sin, persistent=False)

    def forward(self, idx, targets=None, ls=0.0):
        B, T = idx.shape
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(AR[:T])
        if self.big is not None:
            prev = torch.cat([torch.full_like(idx[:, :1], vocab_size), idx[:, :-1]], dim=1)
            e = self.big(prev * vocab_size + idx)
            x = x + (self.big_out(e) if self.big_out is not None else e)
        x = self.drop(x)
        rc = None if self.pos is not None else (self.rc_cos, self.rc_sin)
        for b in self.blocks:
            x = b(x, rc)
        logits = self.head(self.ln_f(x))
        if self.softcap > 0:
            logits = self.softcap * torch.tanh(logits.float() / self.softcap)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   label_smoothing=ls)
        return logits, loss


def ns5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = (X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)).half()
    for _ in range(steps):
        A = torch.bmm(X, X.mT)
        Bm = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, Bm, X, beta=a, alpha=1.0)
    return X.float()


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, mom=0.95, wd=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, mom=mom, wd=wd, ns_steps=ns_steps))
        groups = {}
        for p in self.param_groups[0]["params"]:
            n = getattr(p, "_split", 1)
            r, cols = p.shape[0] // n, p.shape[1]
            self.state[p]["buf"] = torch.zeros_like(p)
            meta = (n, r, cols, r > cols, max(1.0, r / cols) ** 0.5)
            groups.setdefault((min(r, cols), max(r, cols)), []).append((p, meta))
        self.shape_groups = list(groups.values())

    @torch.no_grad()
    def step(self, closure=None):
        g0 = self.param_groups[0]
        lr, mom, wd, steps = g0["lr"], g0["mom"], g0["wd"], g0["ns_steps"]
        for items in self.shape_groups:
            ps = [p for p, _ in items]
            grads = [p.grad for p in ps]
            bufs = [self.state[p]["buf"] for p in ps]
            torch._foreach_mul_(bufs, mom)
            torch._foreach_add_(bufs, grads)
            us = torch._foreach_add(grads, bufs, alpha=mom)
            mats = []
            for u, (_, meta) in zip(us, items):
                n, r, cols, tr, _s = meta
                u = u.view(n, r, cols)
                mats.append(u.mT if tr else u)
            X = ns5(torch.cat(mats, dim=0), steps)
            outs, i = [], 0
            for p, meta in items:
                n, r, cols, tr, _s = meta
                o = X[i:i + n]
                i += n
                outs.append((o.mT if tr else o).reshape(p.shape))
            torch._foreach_mul_(outs, [meta[4] for _, meta in items])
            if wd:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, outs, alpha=-lr)
        return None


@torch.no_grad()
def evaluate(m, T):
    m.eval()
    out = {}
    for name, src in (("train", train_data), ("val", val_data)):
        ls_ = []
        for _ in range(EVAL_ITERS):
            x, y = get_batch(src, EVAL_BATCH, T)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = m(x, y)
            ls_.append(loss.float())
        out[name] = torch.stack(ls_).mean().item()
    m.train()
    return out


def lr_mult(it, iters, c):
    warm = max(10, int(c["warm_frac"] * iters))
    if it < warm:
        return (it + 1) / warm
    if c["sched"] == "wsd":
        cd = max(1, int(c["cd"] * iters))
        if it < iters - cd:
            return 1.0
        prog = (it - (iters - cd)) / cd
        return c["min_frac"] + (1 - c["min_frac"]) * (1 - prog)
    prog = (it - warm) / max(1, iters - warm)
    return c["min_frac"] + (1 - c["min_frac"]) * 0.5 * (1 + math.cos(math.pi * prog))


def adamw(groups, c):
    return torch.optim.AdamW(groups, lr=c["lr"], betas=(0.9, c["beta2"]), fused=True)


def run6(c, seed):
    torch.manual_seed(seed)
    B, T, iters = c["batch_size"], c["block_size"], c["max_iters"]
    m = GPT3(c).to(device)
    m.train()
    named = list(m.named_parameters())
    for n_, p in named:
        if n_.endswith(".qkv.weight"):
            p._split = 3
    params = [p for _, p in named]
    nparams = sum(p.numel() for p in params)
    mu = [p for n_, p in named if c["opt"] == "muon" and n_.startswith("blocks.") and p.dim() == 2]
    ids = {id(p) for p in mu}
    dec = [p for p in params if id(p) not in ids and p.dim() >= 2]
    nod = [p for p in params if id(p) not in ids and p.dim() < 2]
    opts = [(adamw([{"params": dec, "weight_decay": c["wd"]},
                    {"params": nod, "weight_decay": 0.0}], c), c["lr"])]
    if mu:
        opts.append((Muon(mu, lr=c["lr_m"], mom=c["mom"], wd=c["wd_m"], ns_steps=c["ns"]), c["lr_m"]))
    scaler = torch.amp.GradScaler("cuda")
    sampler = EpochSampler(train_data, B, T) if c["sampler"] == "epoch" else None
    ema_d = c["ema"]
    ema = [p.detach().clone() for p in params] if ema_d else None
    torch.cuda.synchronize()
    t0 = perf_counter()
    for it in range(iters):
        mult = lr_mult(it, iters, c)
        for o, base_lr in opts:
            for g in o.param_groups:
                g["lr"] = base_lr * mult
        x, y = sampler.next() if sampler is not None else get_batch(train_data, B, T)
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = m(x, y, c["ls"])
        for o, _ in opts:
            o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o, _ in opts:
            scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for o, _ in opts:
            scaler.step(o)
        scaler.update()
        if ema is not None:
            with torch.no_grad():
                d = min(ema_d, (it + 1) / (it + 10))
                torch._foreach_mul_(ema, d)
                torch._foreach_add_(ema, [p.detach() for p in params], alpha=1 - d)
        if it % 25 == 0 and perf_counter() - t0 > MAX_RUN_S:
            return None
    if ema is not None:
        with torch.no_grad():
            for p, e in zip(params, ema):
                p.copy_(e)
    losses = evaluate(m, T)
    torch.cuda.synchronize()
    el = perf_counter() - t0
    tok = iters * B * T
    return dict(c, train_loss=losses["train"], val_loss=losses["val"], num_parameters=nparams,
                tokens_per_sec=tok / el, total_tokens=tok, training_time_minutes=el / 60.0, seed=seed)


def cl(v):
    return min(max(v, 0.0), 1.0)


def score(r):
    ppl = round(math.exp(r["val_loss"]), 4)
    gap = round(r["val_loss"] - r["train_loss"], 6)
    tok = max(r["total_tokens"], TOK_FLOOR)
    return (40 * cl((15 - ppl) / 12) + 10 * cl((1.5e9 - r["num_parameters"]) / (1.5e9 - 1e6)) + 10
            + 10 * cl(math.log(1e8 / tok) / math.log(1000)) + 30 * cl(1 - gap / 3))


def key(r):
    return score(r) - (0.0 if round(r["tokens_per_sec"], 2) >= TPS_OK else 3.0)


COLS = [
    "id", "timestamp", "experiment_id", "train_loss", "val_loss", "val_minus_train",
    "train_perplexity", "val_perplexity", "block_size", "batch_size", "vocab_size",
    "learning_rate", "max_iters", "eval_interval", "num_parameters", "best_val_loss",
    "tokens_per_sec", "total_tokens_processed", "training_time_minutes",
]


def write_submission(r, path):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerow({
            "id": 1, "timestamp": ts, "experiment_id": f"exp_{ts}_1",
            "train_loss": f"{r['train_loss']:.6f}", "val_loss": f"{r['val_loss']:.6f}",
            "val_minus_train": f"{r['val_loss'] - r['train_loss']:.6f}",
            "train_perplexity": f"{math.exp(r['train_loss']):.4f}",
            "val_perplexity": f"{math.exp(r['val_loss']):.4f}",
            "block_size": int(r["block_size"]), "batch_size": int(r["batch_size"]),
            "vocab_size": vocab_size, "learning_rate": r["lr"],
            "max_iters": int(r["max_iters"]), "eval_interval": int(r["max_iters"]),
            "num_parameters": int(r["num_parameters"]),
            "best_val_loss": f"{r['val_loss']:.6f}",
            "tokens_per_sec": f"{r['tokens_per_sec']:.2f}",
            "total_tokens_processed": int(r["total_tokens"]),
            "training_time_minutes": f"{r['training_time_minutes']:.2f}",
        })


FIX6 = dict(n_embd=320, dropout=0.0, beta2=0.99, arch="v3", pos="rope", act="relu2", qknorm=True, zinit=False,
            softcap=0.0, opt="muon", wd_m=0.0, sampler="epoch", ema=0.0, ls=0.0, sched="wsd")
SHAPES = [(650, 16, 96), (600, 16, 104), (625, 16, 100), (558, 16, 112), (533, 18, 104), (520, 20, 96),
          (480, 20, 104), (400, 24, 104), (343, 28, 104), (300, 32, 104)]
SPACE6 = dict(
    n_layer=[2, 3],
    n_head=[4, 5],
    ff_mult=[5, 6, 7],
    bigram=[16, 24, 32, 48],
    lr=[0.0015, 0.002, 0.003, 0.004, 0.005],
    lr_m=[0.017, 0.02, 0.024, 0.028],
    wd=[0.05, 0.1, 0.2, 0.3],
    min_frac=[0.0, 0.05, 0.1],
    warm_frac=[0.15, 0.2, 0.25, 0.3],
    cd=[0.3, 0.4, 0.5, 0.6],
    tie=[True, False],
    mom=[0.8, 0.85, 0.9, 0.95],
    norm=["ln", "rms"],
    bias=[True, False],
    qks=[0.75, 1.0, 1.25],
    ns=[4, 5],
    shape=list(range(len(SHAPES))),
)
K6 = list(SPACE6)
A6 = dict(n_layer=2, n_head=5, ff_mult=6, bigram=32, lr=0.003, lr_m=0.02, wd=0.2, min_frac=0.0, warm_frac=0.25,
          cd=0.4, tie=True, mom=0.9, norm="rms", bias=True, qks=1.0, ns=5, shape=1)
assert set(A6) == set(K6) and all(A6[k] in SPACE6[k] for k in K6)


def full6(c):
    it, B, T = SHAPES[c["shape"]]
    d = dict(FIX6)
    d.update({k: v for k, v in c.items() if k != "shape"})
    d.update(max_iters=it, batch_size=B, block_size=T)
    return d


def valid6(c):
    if 320 % c["n_head"] or (320 // c["n_head"]) % 2:
        return False
    if c["n_layer"] >= 3 and SHAPES[c["shape"]][1] < 24:
        return False
    return c["warm_frac"] + c["cd"] <= 1.0


def ck6(c):
    return tuple(c[k] for k in K6)


def cfg6(r):
    return {k: r[k] for k in K6}


def diff6(c):
    s = [f"{k}={'x'.join(map(str, SHAPES[c[k]])) if k == 'shape' else c[k]}" for k in K6 if c[k] != A6[k]]
    return " ".join(s) or "(A)"


def mut6(c, n):
    for _ in range(300):
        d = dict(c)
        for k in random.sample(K6, n):
            vals = SPACE6[k]
            if k == "shape":
                d[k] = random.choice(vals)
            else:
                i = vals.index(d[k])
                d[k] = vals[max(0, min(len(vals) - 1, i + random.choice([-1, 1])))]
        if valid6(d) and ck6(d) != ck6(c):
            return d
    return None


stats, cfg_of, prior_of, runs = {}, {}, {}, []
n_runs = 0
LOG_FIELDS = None


def post(k_):
    ks = stats[k_]
    return ((K0 * prior_of.get(k_, PRIOR) + sum(ks)) / (K0 + len(ks)), SIGMA / math.sqrt(K0 + len(ks)))


def top_cfgs(m):
    return sorted(stats, key=lambda k_: -post(k_)[0])[:m]


def ts_pick():
    best, bv = None, -1e9
    for k_ in top_cfgs(5):
        mu, sd = post(k_)
        v = random.gauss(mu, sd)
        if v > bv:
            best, bv = k_, v
    return best


def log_row(r):
    global LOG_FIELDS
    first = LOG_FIELDS is None
    if first:
        LOG_FIELDS = list(r)
    with open(LOG6, "w" if first else "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if first:
            w.writeheader()
        w.writerow(r)


def run_cfg(c, tag):
    global n_runs
    n_runs += 1
    try:
        r = run6(full6(c), SEED0 + 60000 + n_runs)
    except Exception:
        traceback.print_exc()
        return "erro"
    if r is None or not (math.isfinite(r["val_loss"]) and math.isfinite(r["train_loss"])):
        print(f"{n_runs:5d} {tag:8s} descartada (tempo ou NaN) | {diff6(c)}", flush=True)
        return None
    r.update(shape=c["shape"], tag=tag, score=score(r), key=key(r))
    k_ = ck6(c)
    stats.setdefault(k_, []).append(r["key"])
    cfg_of[k_] = c
    runs.append(r)
    log_row(r)
    slow = " LENTA" if r["key"] < r["score"] else ""
    print(f"{n_runs:5d} {tag:8s} nota={r['score']:.4f}{slow} ppl={math.exp(r['val_loss']):.4f} "
          f"gap={r['val_loss'] - r['train_loss']:.4f} tps={r['tokens_per_sec']:,.0f} n={len(stats[k_])} | {diff6(c)}",
          flush=True)
    return r


def ok_runs():
    return [r for r in runs if round(r["tokens_per_sec"], 2) >= TPS_OK]


def export():
    best = sorted(ok_runs(), key=lambda r: -r["score"])[:6]
    for i, r in enumerate(best, 1):
        write_submission(r, f"s6_{i}.csv")
    zone = sorted([r for r in runs if TPS_ZONE <= round(r["tokens_per_sec"], 2) < TPS_OK],
                  key=lambda r: -r["score"])
    z = zone[0] if zone and (not best or zone[0]["score"] > best[0]["score"] + 0.03) else None
    if z is not None:
        write_submission(z, "s6_zona.csv")
    return best, z


def summary(final):
    best, z = export()
    L = [f"{'RESUMO FINAL' if final else 'PARCIAL'} | {len(runs)} runs em {(perf_counter() - T_START) / 60:.0f} min | "
         f"{len(ok_runs())} com tok/s >= {TPS_OK:,} | {len(stats)} configs | {GPU_NAME}"]
    a = sorted(r["tokens_per_sec"] for r in runs if ck6(cfg6(r)) == ck6(A6))
    if a:
        L.append(f"tok/s da config A: mediana {a[len(a) // 2]:,.0f} | min {a[0]:,.0f} | n={len(a)}")
    L.append("melhores configs (post = media encolhida; n>=3):")
    for k_ in [k_ for k_ in top_cfgs(len(stats)) if len(stats[k_]) >= 3][:8]:
        ks = stats[k_]
        L.append(f"  post={post(k_)[0]:.3f} media={sum(ks) / len(ks):.3f} n={len(ks):3d} max={max(ks):.3f} | "
                 f"{diff6(cfg_of[k_])}")
    L.append("arquivos (nota prevista no Kaggle):")
    for i, r in enumerate(best, 1):
        L.append(f"  s6_{i}.csv  {r['score']:.5f}  ppl={math.exp(r['val_loss']):.4f} "
                 f"gap={r['val_loss'] - r['train_loss']:.6f} tps={r['tokens_per_sec']:,.2f} seed={r['seed']} | "
                 f"{diff6(cfg6(r))}")
    if z is not None:
        L.append(f"  s6_zona.csv {z['score']:.5f} so se {z['tokens_per_sec']:,.0f} tok/s for livre (NAO validado)")
    txt = "\n".join(L)
    print("\n" + txt + "\n", flush=True)
    if final:
        Path("resumo6.txt").write_text(txt + "\n", encoding="utf-8")
    return best


run6(dict(full6(A6), n_embd=64, n_head=4, ff_mult=4, max_iters=30, batch_size=64, block_size=64, lr=1e-3), 0)
print("aquecimento ok", flush=True)

Q0 = [dict(), dict(n_head=4), dict(lr=0.005, min_frac=0.1, norm="ln", shape=0),
      dict(lr=0.005, min_frac=0.1, norm="ln", wd=0.3, shape=0), dict(n_head=4, cd=0.5), dict(lr=0.002),
      dict(lr_m=0.024), dict(cd=0.5), dict(bias=False), dict(tie=False), dict(bigram=24), dict(mom=0.85),
      dict(mom=0.8), dict(wd=0.1), dict(shape=2), dict(shape=4), dict(ns=4), dict(qks=0.75), dict(ff_mult=7),
      dict(warm_frac=0.2), dict(lr=0.002, lr_m=0.024, cd=0.5), dict(bias=False, tie=False),
      dict(n_layer=3, shape=7), dict(n_layer=3, shape=8), dict(n_layer=3, shape=9),
      dict(n_layer=3, shape=9, lr=0.004, lr_m=0.028)]
queue = []
for o in (Q0 if MODE == "noite" else Q0[:3]):
    c = dict(A6, **o)
    assert valid6(c), o
    queue += [c] * (2 if MODE == "noite" else 1)

random.seed(SEED0 + 6)
T_START = perf_counter()
last_sum, fails = T_START, 0
try:
    while perf_counter() - T_START < BUDGET_S:
        frac = (perf_counter() - T_START) / BUDGET_S
        if queue:
            c, tag = queue.pop(0), "inicial"
        else:
            k_ = ts_pick()
            if k_ is None:
                c, tag = dict(A6), "inicial"
            else:
                c, tag = cfg_of[k_], "semente"
                p_new = 0.35 if frac < 0.35 else (0.15 if frac < 0.7 else 0.05)
                if random.random() < p_new:
                    if random.random() < 0.2:
                        o2 = cfg_of[ts_pick()]
                        d = {k: random.choice([c[k], o2[k]]) for k in K6}
                        if not valid6(d) or ck6(d) in stats:
                            d = mut6(c, 1)
                    else:
                        d = mut6(c, 1 if random.random() < 0.7 else 2)
                    if d is not None and ck6(d) not in stats:
                        prior_of[ck6(d)] = post(k_)[0] - CHILD_DROP
                        c, tag = d, "nova"
                    elif d is not None:
                        c = d
        r = run_cfg(c, tag)
        fails = fails + 1 if r == "erro" else 0
        if fails >= 5:
            print("5 erros seguidos; encerrando a busca", flush=True)
            break
        if n_runs % 100 == 0:
            gc.collect()
        if perf_counter() - last_sum > 1800:
            last_sum = perf_counter()
            summary(False)
except KeyboardInterrupt:
    print("interrompido; exportando o que ja foi medido", flush=True)

best = summary(True)
if MODE == "teste":
    print("TESTE OK: pode fazer o Save Version" if len(runs) >= 3 and best else "TESTE COM PROBLEMA: me mande a saida",
          flush=True)
else:
    print("FIM", flush=True)
