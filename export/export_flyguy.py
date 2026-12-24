# Exports flyguy (adventure-gpt, MIT; wiring: Janelia FlyEM male CNS, CC BY 4.0) for the Luau runtime.
# Re-lays each hop out by SOURCE neuron so a neuron that does not fire can skip all its connections,
# checks a numpy copy of that forward pass against flyguy's own, and measures how sparse firing is.
import base64, json, os, sys, struct
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "vendor", "flyguy")
sys.path.insert(0, ROOT)
from flyguy.fly import FlyActor  # noqa: E402
from flyguy.obs import ObsBuilder  # noqa: E402
from flyguy.state import ARENA_DIM, CAR_DIM, A, C, PAD_POSITIONS  # noqa: E402

ck = torch.load(os.path.join(ROOT, "bot", "model.pt"), map_location="cpu", weights_only=True)
cfg = ck["config"]["model"]
ob = ObsBuilder("cpu", ball_pred=cfg["ball_pred"], opp_inputs=cfg["opp_inputs"])
OBS = ob.obs_dim
actor = FlyActor(os.path.join(ROOT, cfg["fly_graph"]), OBS, 90, hops=cfg["fly_hops"], fan=cfg["fly_fan"])
sd = {k[6:]: v for k, v in ck["model"].items() if k.startswith("actor.")}
missing = actor.load_state_dict(sd, strict=False)
print("obs", OBS, "missing", missing.missing_keys, "unexpected", missing.unexpected_keys)
actor.eval()
print(actor.describe())

with torch.no_grad():
    thr = torch.nn.functional.softplus(actor.theta).numpy()
    gain = actor.gain.numpy()
    w = actor.w.numpy()
H = actor.hops
sizes = actor.sizes
in_crow = actor.in_crow.numpy()
in_ci = actor.in_c.numpy()
in_w = actor.in_w.detach().numpy()
in_b = actor.in_b.detach().numpy()
n0 = actor.n0.numpy()
hops = []
for k in range(1, H + 1):
    g = lambda s: getattr(actor, f"{s}{k}").numpy()
    rows = g("n")
    drow = np.full(len(rows), -1, np.int64)
    drow[g("s")] = g("d")
    hops.append(
        dict(
            tcrow=g("tcrow"),
            tci=g("tci"),
            w=w[g("e")[g("tperm")]],
            gain=gain[rows],
            thr=thr[rows],
            drow=drow,
            n=len(rows),
        )
    )
dn_rows = actor.dn_rows.numpy()
W_out = actor.out.weight.detach().numpy()
b_out = actor.out.bias.detach().numpy()


def forward(x, count=None):
    """By-source forward, same as the Luau runtime. x: (OBS,)"""
    drive = np.zeros(sizes[0])
    for r in range(sizes[0]):
        a, b = in_crow[r], in_crow[r + 1]
        drive[r] = in_w[a:b] @ x[in_ci[a:b]]
    drive += in_b
    h = np.maximum(gain[n0] * drive - thr[n0], 0)
    steps = 0
    for hp in hops:
        z = np.zeros(hp["n"])
        live = np.nonzero(h > 0)[0]
        for s in live:
            a, b = hp["tcrow"][s], hp["tcrow"][s + 1]
            z[hp["tci"][a:b]] += hp["w"][a:b] * h[s]
            steps += b - a
        m = hp["drow"] >= 0
        z[m] += drive[hp["drow"][m]]
        h = np.maximum(hp["gain"] * z - hp["thr"], 0)
    if count is not None:
        count.append(steps)
    return W_out @ h[dn_rows] + b_out


# Realistic observations: random but plausible 1v0 freeplay states through flyguy's own ObsBuilder.
rng = np.random.default_rng(3)


def state():
    arena = np.zeros((1, ARENA_DIM), np.float32)
    cars = np.zeros((1, 6, CAR_DIM), np.float32)
    arena[0, A.BALL_POS] = [rng.uniform(-3500, 3500), rng.uniform(-4500, 4500), rng.choice([93, rng.uniform(93, 1200)])]
    arena[0, A.BALL_VEL] = rng.normal(0, 800, 3)
    arena[0, A.PAD_ACTIVE] = rng.random(34) > 0.2
    c = cars[0, 0]
    c[C.PRESENT] = 1
    c[C.TEAM] = 0
    c[C.POS] = [rng.uniform(-3500, 3500), rng.uniform(-4500, 4500), 17]
    yaw = rng.uniform(-np.pi, np.pi)
    c[C.FORWARD] = [np.cos(yaw), np.sin(yaw), 0]
    c[C.UP] = [0, 0, 1]
    c[C.VEL] = np.array(c[C.FORWARD]) * rng.uniform(0, 2300)
    c[C.BOOST] = rng.uniform(0, 100)
    c[C.ON_GROUND] = 1
    prev = torch.zeros(1, 8)
    return ob.build(
        torch.from_numpy(arena),
        torch.from_numpy(cars),
        prev,
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
    )[0].numpy()


counts, agree, maxerr = [], 0, 0
for t in range(8):
    x = state()
    with torch.no_grad():
        ref = (
            actor._forward_cpu(torch.from_numpy(x)[None]).numpy()[0] if os.environ.get("FLYGUY_NATIVE") == "0" else None
        )
        if ref is None:
            os.environ["FLYGUY_NATIVE"] = "0"
            ref = actor._forward_cpu(torch.from_numpy(x)[None]).numpy()[0]
    mine = forward(x.astype(np.float64), counts)
    maxerr = max(maxerr, np.abs(ref - mine).max())
    agree += ref.argmax() == mine.argmax()
print("max err", maxerr, "argmax agree", agree, "/ 8", "connection steps per decision", counts, "of", actor.used)


# Blob: header of int32 sizes, then arrays. Indices as uint16 when they fit, else int32.
def idx(a, limit):
    return np.asarray(a, "<u2") if limit < 65535 else np.asarray(a, "<i4")


parts, layout = [], []


def add(name, arr):
    arr = np.ascontiguousarray(arr)
    parts.append(arr.tobytes())
    layout.append([name, str(arr.dtype), int(arr.size)])


add("in_crow", np.asarray(in_crow, "<i4"))
add("in_ci", idx(in_ci, OBS))
add("in_w", np.asarray(in_w, "<f4"))
add("in_b", np.asarray(in_b, "<f4"))
add("g0", np.asarray(gain[n0], "<f4"))
add("t0", np.asarray(thr[n0], "<f4"))
for k, hp in enumerate(hops):
    add(f"h{k}_crow", np.asarray(hp["tcrow"], "<i4"))
    add(f"h{k}_ci", idx(hp["tci"], hp["n"]))
    add(f"h{k}_w", np.asarray(hp["w"], "<f4"))
    add(f"h{k}_g", np.asarray(hp["gain"], "<f4"))
    add(f"h{k}_t", np.asarray(hp["thr"], "<f4"))
    add(f"h{k}_d", np.asarray(hp["drow"], "<i4"))
add("dn", np.asarray(dn_rows, "<i4"))
add("ow", np.asarray(W_out, "<f4"))
add("ob", np.asarray(b_out, "<f4"))
blob = b"".join(parts)
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
open(os.path.join(HERE, "build", "flyguy_weights.txt"), "w").write(base64.b64encode(blob).decode())
json.dump({"obs": OBS, "sizes": sizes, "layout": layout}, open(os.path.join(HERE, "build", "flyguy_layout.json"), "w"))
x = state()
json.dump(
    {"x": x.tolist(), "logits": forward(x.astype(np.float64)).tolist()},
    open(os.path.join(HERE, "build", "flyguy_test.json"), "w"),
)
print("blob MB", len(blob) / 1e6, "base64 MB", len(blob) * 4 / 3 / 1e6, "sizes", sizes)
for l in layout:
    print(l)
