"""Score multiple-choice options with OLMo 2 1B pretraining checkpoints.

Saves, per question and option: summed log-probability after the question, option length in
characters and tokens, and which option is right.
"""
import argparse, json, os, re, shutil, time, urllib.request, urllib.parse
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO = "allenai/OLMo-2-0425-1B"
HF = "https://huggingface.co"
STEPS = [10000, 40000, 160000, 640000, 1907359]   # 21B, 84B, 336B, 1.3T and 4T tokens

def get(url, path):
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
                want = r.headers.get("Content-Length")
            if want and os.path.getsize(path) != int(want): raise IOError("short read")
            return path
        except Exception as e:
            print("retry", k, type(e).__name__, e, flush=True); time.sleep(5 * (k + 1))
    raise SystemExit("download failed: " + url)

def questions(tmp, n, seed=0):
    rng, out = np.random.default_rng(seed), []
    src = {"sciq": ("allenai/sciq", "data/test-00000-of-00001.parquet"),
           "arc_easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
           "obqa": ("allenai/openbookqa", "main/test-00000-of-00001.parquet")}
    for (d, (repo, f)), k in zip(src.items(), n):
        p = os.path.join(tmp, d + ".parquet")
        if not os.path.exists(p): get(f"{HF}/datasets/{repo}/resolve/main/{f}", p)
        rows = []
        for r in pd.read_parquet(p).to_dict("records"):
            if d == "sciq":
                q, opts, a = r["question"], [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0
            else:
                q = r["question"] if d == "arc_easy" else r["question_stem"]
                opts, lab = list(r["choices"]["text"]), list(r["choices"]["label"])
                if len(opts) != 4: continue
                a = lab.index(r["answerKey"])
            order = rng.permutation(4)
            rows.append((d, q.strip(), [opts[i].strip() for i in order], int(np.where(order == a)[0][0])))
        out += [rows[i] for i in np.sort(rng.permutation(len(rows))[:k])]
    return out

def pack(items, dtype):
    """Each row is question + four options in one sequence. A 4-D mask hides the options from each other and
    positions restart after the question, so every option is scored as if it followed the question alone."""
    L = max(len(p) + sum(map(len, o)) for p, o in items); B = len(items)
    x = torch.zeros(B, L, dtype=torch.long); pos = torch.zeros(B, L, dtype=torch.long)
    see = torch.zeros(B, L, L, dtype=torch.bool); see[:] = torch.eye(L, dtype=torch.bool)
    idx = []                                      # row, position that predicts, target token, option
    for r, (p, os_) in enumerate(items):
        n = len(p); x[r, :n] = torch.tensor(p); pos[r, :n] = torch.arange(n)
        see[r, :n, :n] = torch.ones(n, n, dtype=torch.bool).tril(); at = n
        for k, o in enumerate(os_):
            m = len(o); x[r, at:at + m] = torch.tensor(o); pos[r, at:at + m] = torch.arange(n, n + m)
            see[r, at:at + m, :n] = True; see[r, at:at + m, at:at + m] = torch.ones(m, m, dtype=torch.bool).tril()
            idx += [(r, n - 1 if q == 0 else at + q - 1, t, k) for q, t in enumerate(o)]; at += m
    mask = torch.zeros(B, 1, L, L, dtype=dtype).masked_fill(~see[:, None], torch.finfo(dtype).min)
    return x, pos, mask, idx

@torch.no_grad()
def score(model, items, budget=1500):
    res = np.zeros((len(items), 4)); size = [len(p) + sum(map(len, o)) for p, o in items]; b = []
    def run(b):
        x, pos, mask, idx = pack([items[i] for i in b], model.dtype); r, q, t, k = map(list, zip(*idx))
        h = model.model(input_ids=x, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state[r, q]
        lp = torch.log_softmax(model.lm_head(h).float(), -1)[torch.arange(len(t)), t]
        np.add.at(res, (np.array(b)[r], k), lp.double().numpy())
    for i in np.argsort(size):
        if b and (len(b) + 1) * size[i] > budget: run(b); b = []
        b.append(int(i))
    run(b); return res

def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", default="data"); a.add_argument("--tmp", default="/tmp/olmo")
    a.add_argument("--n", type=int, nargs=3, default=[1000, 500, 500]); a.add_argument("--only", type=int, nargs="*"); a = a.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    qs = questions(a.tmp, a.n)
    refs = [b["name"] for b in json.load(urllib.request.urlopen(f"{HF}/api/models/{REPO}/refs"))["branches"]]
    by = {int(re.search(r"step(\d+)", b)[1]): b for b in refs if b.startswith("stage1")}
    jobs = [(9999999, "main")] + [(s, by[s]) for s in STEPS]
    if a.only: jobs = [j for j in jobs if j[0] in a.only]
    for step, branch in jobs:
        out = f"{a.out}/{branch}.npz"
        if os.path.exists(out): continue
        t0 = time.time(); d = f"{a.tmp}/ck"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        base = f"{HF}/{REPO}/resolve/{urllib.parse.quote(branch)}"
        files = [f["path"] for f in json.load(urllib.request.urlopen(f"{HF}/api/models/{REPO}/tree/{urllib.parse.quote(branch)}"))]
        for f in files:
            if f.endswith((".safetensors", ".json", ".txt")): get(f"{base}/{f}", f"{d}/{f}")
        t1 = time.time()
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).eval()
        P = [tok(f"Question: {q}\nAnswer:", add_special_tokens=False).input_ids for _, q, _, _ in qs]
        O = [[tok(" " + o, add_special_tokens=False).input_ids for o in opts] for _, _, opts, _ in qs]
        lp = score(model, list(zip(P, O)))
        np.savez(out, data=np.array([q[0] for q in qs]), gold=np.array([q[3] for q in qs]), lp=lp,
                 chars=np.array([[len(o) for o in q[2]] for q in qs]), toks=np.array([[len(o) for o in os_] for os_ in O]))
        acc = [(((lp / np.array([[len(o) for o in q[2]] for q in qs])).argmax(1) == np.array([q[3] for q in qs]))[[q[0] == d_ for q in qs]]).mean() for d_ in ("sciq", "arc_easy", "obqa")]
        print(branch, "acc", np.round(acc, 3), f"download {t1-t0:.0f}s score {time.time()-t1:.0f}s", flush=True)
        del model
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__": main()
