# Exports Necto (Rolv-Arild et al., CC BY-NC-SA 4.0) for the Luau runtime and checks a numpy copy
# of the forward pass against PyTorch.
import base64, json, os
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vendor", "Necto", "rlbot-support", "Necto")
m = torch.jit.load(os.path.join(SRC, "necto-model.pt"))
P = {k: v.detach().double().numpy() for k, v in m.named_parameters()}
a = getattr(m.net.earl.blocks, "0").attention
HEADS = int(a.code_with_constants[1].const_mapping["c0"])
print("heads", HEADS)
relu = lambda x: np.maximum(x, 0)


def lin(x, n):
    return x @ P[n + ".weight"].T + P[n + ".bias"]


def forward(q, kv):
    x = relu(lin(relu(lin(q, "net.earl.query_preprocess.0")), "net.earl.query_preprocess.2"))
    e = relu(lin(relu(lin(kv, "net.earl.key_value_preprocess.0")), "net.earl.key_value_preprocess.2"))
    p = "net.earl.blocks.0."
    W, B = P[p + "attention.in_proj_weight"], P[p + "attention.in_proj_bias"]
    Q = x @ W[:128].T + B[:128]
    K = e @ W[128:256].T + B[128:256]
    V = e @ W[256:].T + B[256:]
    hd = 128 // HEADS
    out = np.zeros(128)
    for h in range(HEADS):
        s = slice(h * hd, h * hd + hd)
        sc = K[:, s] @ Q[s] / np.sqrt(hd)
        w = np.exp(sc - sc.max())
        w /= w.sum()
        out[s] = w @ V[:, s]
    x = x + lin(out, p + "attention.out_proj")
    x = x + lin(relu(lin(x, p + "linear1")), p + "linear2")
    return lin(relu(x), "net.output.linear")


rng = np.random.default_rng(2)
for t in range(5):
    q = rng.normal(0, 0.5, 32)
    kv = rng.normal(0, 0.5, (36, 24))
    with torch.no_grad():
        out, _ = m(
            (
                torch.tensor(q, dtype=torch.float32)[None, None],
                torch.tensor(kv, dtype=torch.float32)[None],
                torch.zeros(1, 36),
            )
        )
    ref = torch.cat([o.reshape(-1) for o in out]).numpy()
    mine = forward(q, kv)
    assert np.abs(ref - mine).max() < 1e-3, (t, np.abs(ref - mine).max())
print("numpy forward matches torch")

order = []
for n in [
    "net.earl.query_preprocess.0",
    "net.earl.query_preprocess.2",
    "net.earl.key_value_preprocess.0",
    "net.earl.key_value_preprocess.2",
]:
    order += [P[n + ".weight"], P[n + ".bias"]]
p = "net.earl.blocks.0."
order += [
    P[p + "attention.in_proj_weight"],
    P[p + "attention.in_proj_bias"],
    P[p + "attention.out_proj.weight"],
    P[p + "attention.out_proj.bias"],
    P[p + "linear1.weight"],
    P[p + "linear1.bias"],
    P[p + "linear2.weight"],
    P[p + "linear2.bias"],
    P["net.output.linear.weight"],
    P["net.output.linear.bias"],
]
blob = b"".join(np.asarray(x, dtype="<f4").tobytes() for x in order)
open(os.path.join(HERE, "build", "necto_weights.txt"), "w").write(base64.b64encode(blob).decode())
q = rng.normal(0, 0.5, 32)
kv = rng.normal(0, 0.5, (36, 24))
json.dump(
    {"q": q.tolist(), "kv": kv.tolist(), "logits": forward(q, kv).tolist()},
    open(os.path.join(HERE, "build", "necto_test.json"), "w"),
)
print("floats", len(blob) // 4, [np.asarray(x).size for x in order])
