# Exports Nexto (Rolv-Arild, CC BY-NC-SA 4.0) into a flat float32 blob the Luau runtime reads.
# The action head runs on a constant table, so it is folded into one 90x128 matrix here.
# Also checks a numpy copy of the Luau forward pass against PyTorch.
import base64, json, struct, sys, os
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vendor", "Necto", "rlbot-support", "Nexto")
sys.path.insert(0, SRC)
m = torch.jit.load(os.path.join(SRC, "nexto-model.pt"))
P = {k: v.detach().double().numpy() for k, v in m.named_parameters()}


def lookup_table():
    a = []
    for th in (-1, 0, 1):
        for st in (-1, 0, 1):
            for bo in (0, 1):
                for hb in (0, 1):
                    if bo == 1 and th != 1:
                        continue
                    a.append([th or bo, st, 0, st, 0, 0, bo, hb])
    for pi in (-1, 0, 1):
        for ya in (-1, 0, 1):
            for ro in (-1, 0, 1):
                for ju in (0, 1):
                    for bo in (0, 1):
                        if ju == 1 and ya != 0:
                            continue
                        if pi == ro == ju == 0:
                            continue
                        hb = ju == 1 and (pi != 0 or ya != 0 or ro != 0)
                        a.append([bo, ya, pi, ya, ro, ju, bo, hb])
    return np.array(a, dtype=np.float64)


LUT = lookup_table()
assert LUT.shape == (90, 8)
relu = lambda x: np.maximum(x, 0)


def lin(x, w, b):
    return x @ P[w].T + P[b]


# Action embeddings (constant) and the folded head.
A = LUT
for i in (0, 2, 4):
    A = relu(A @ P[f"net.output.net.{i}.weight"].T + P[f"net.output.net.{i}.bias"])
HEAD_W = A @ P["net.output.emb_convertor.weight"]  # 90 x 128
HEAD_B = A @ P["net.output.emb_convertor.bias"]  # 90


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def forward(q, kv):
    """q: (32,), kv: (N,24) -> logits (90,). Same steps as the Luau runtime."""
    x = relu(
        lin(
            relu(lin(q, "net.earl.query_preprocess.0.weight", "net.earl.query_preprocess.0.bias")),
            "net.earl.query_preprocess.2.weight",
            "net.earl.query_preprocess.2.bias",
        )
    )
    e = relu(
        lin(
            relu(lin(kv, "net.earl.key_value_preprocess.0.weight", "net.earl.key_value_preprocess.0.bias")),
            "net.earl.key_value_preprocess.2.weight",
            "net.earl.key_value_preprocess.2.bias",
        )
    )
    for b in range(2):
        p = f"net.earl.blocks.{b}."
        qn = layer_norm(x, P[p + "norm1.weight"], P[p + "norm1.bias"])
        en = layer_norm(e, P[p + "norm2.weight"], P[p + "norm2.bias"])
        W, B = P[p + "attention.in_proj_weight"], P[p + "attention.in_proj_bias"]
        Q = qn @ W[:128].T + B[:128]
        K = en @ W[128:256].T + B[128:256]
        V = en @ W[256:].T + B[256:]
        out = np.zeros(128)
        for h in range(4):
            s = slice(h * 32, h * 32 + 32)
            sc = K[:, s] @ Q[s] / np.sqrt(32)
            w = np.exp(sc - sc.max())
            w /= w.sum()
            out[s] = w @ V[:, s]
        x = x + lin(out, p + "attention.out_proj.weight", p + "attention.out_proj.bias")
        h1 = relu(
            lin(layer_norm(x, P[p + "norm3.weight"], P[p + "norm3.bias"]), p + "linear1.weight", p + "linear1.bias")
        )
        x = x + lin(h1, p + "linear2.weight", p + "linear2.bias")
    return HEAD_W @ relu(x) + HEAD_B


# Check against PyTorch on random inputs shaped like real ones.
rng = np.random.default_rng(1)
for t in range(5):
    q = rng.normal(0, 0.5, 32)
    kv = rng.normal(0, 0.5, (37, 24))
    with torch.no_grad():
        out, _ = m(
            (
                torch.tensor(q, dtype=torch.float32)[None, None],
                torch.tensor(kv, dtype=torch.float32)[None],
                torch.zeros(1, 37),
            )
        )
    ref = out.numpy().reshape(-1)
    mine = forward(q, kv)
    err = np.abs(ref - mine).max()
    assert err < 1e-3 and ref.argmax() == mine.argmax(), (t, err)
print("numpy forward matches torch")

# Blob layout (all float32, row-major, weight rows = output units). Order must match nexto.lua.
order = [
    ("qp0w", P["net.earl.query_preprocess.0.weight"]),
    ("qp0b", P["net.earl.query_preprocess.0.bias"]),
    ("qp2w", P["net.earl.query_preprocess.2.weight"]),
    ("qp2b", P["net.earl.query_preprocess.2.bias"]),
    ("kv0w", P["net.earl.key_value_preprocess.0.weight"]),
    ("kv0b", P["net.earl.key_value_preprocess.0.bias"]),
    ("kv2w", P["net.earl.key_value_preprocess.2.weight"]),
    ("kv2b", P["net.earl.key_value_preprocess.2.bias"]),
]
for b in range(2):
    p = f"net.earl.blocks.{b}."
    for n in [
        "norm1.weight",
        "norm1.bias",
        "norm2.weight",
        "norm2.bias",
        "attention.in_proj_weight",
        "attention.in_proj_bias",
        "attention.out_proj.weight",
        "attention.out_proj.bias",
        "norm3.weight",
        "norm3.bias",
        "linear1.weight",
        "linear1.bias",
        "linear2.weight",
        "linear2.bias",
    ]:
        order.append((f"b{b}.{n}", P[p + n]))
order += [("headw", HEAD_W), ("headb", HEAD_B), ("lut", LUT)]
blob = b"".join(np.asarray(a, dtype="<f4").tobytes() for _, a in order)
layout = [[n, int(np.asarray(a).size)] for n, a in order]
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
with open(os.path.join(HERE, "build", "nexto_weights.txt"), "w") as f:
    f.write(base64.b64encode(blob).decode())
json.dump(layout, open(os.path.join(HERE, "build", "nexto_layout.json"), "w"))

# A fixed test vector so the Luau port can be checked in game.
q = rng.normal(0, 0.5, 32)
kv = rng.normal(0, 0.5, (37, 24))
json.dump(
    {"q": q.tolist(), "kv": kv.tolist(), "logits": forward(q, kv).tolist()},
    open(os.path.join(HERE, "build", "nexto_test.json"), "w"),
)
print("floats", len(blob) // 4, "base64 bytes", len(base64.b64encode(blob)))
