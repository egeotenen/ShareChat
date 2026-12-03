"""Multilingual 3-class sentiment (neg/neu/pos) for the assistant message and the
user prompt in each reply triple. Model: cardiffnlp/twitter-xlm-roberta-base-sentiment
(XLM-R, 8 training languages, zero-shot elsewhere). Texts truncated to 256 tokens.
Writes <pairs>_sent.pkl with columns {a,p}_neg, {a,p}_neu, {a,p}_pos."""
import sys, os, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
PAIRS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat/derived/pairs_chatgpt.pkl")
MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModelForSequenceClassification.from_pretrained(MODEL).to(dev).eval()
labels = [mdl.config.id2label[i].lower() for i in range(3)]   # negative, neutral, positive

def score(texts, bs=64):
    texts = [str(t)[:2000] if isinstance(t, str) and t.strip() else "" for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 3), dtype=np.float32); t0 = time.time()
    for i in range(0, len(texts), bs):
        idx = order[i:i+bs]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out[idx] = torch.softmax(mdl(**enc).logits.float(), -1).cpu().numpy()
        if (i // bs) % 500 == 0:
            print(f"  {i:,}/{len(texts):,}  {time.time()-t0:.0f}s", flush=True)
    return out

df = pd.read_pickle(PAIRS)
res = pd.DataFrame(index=df.index)
for col, pre in [("assistant_text", "a"), ("prompt_text", "p")]:
    uniq = pd.Series(df[col].unique())
    print(f"{col}: {len(uniq):,} unique texts", flush=True)
    s = score(uniq.tolist())
    m = pd.DataFrame(s, columns=[f"{pre}_{l[:3]}" for l in labels]); m[col] = uniq.values
    res = res.join(df[[col]].merge(m, on=col, how="left").set_index(df.index).drop(columns=col))
res.to_pickle(PAIRS.replace(".pkl", "_sent.pkl"))
print("done", res.describe().round(3).to_string())
