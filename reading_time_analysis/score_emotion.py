"""Emotion, sentiment and negative-emotion-word scores for English ChatGPT reply triples.

For each triple (user prompt -> assistant answer [t1] -> user reply [t2]) scores:
  user reply  (r_*)  : the user's own message that ends the gap t2 - t1
  user prompt (p_*)  : the user's previous message (also their own)
  assistant   (a_*)  : the message being read (control)

Models (English only, all run locally):
  emotion   : j-hartmann/emotion-english-distilroberta-base  -> P(anger, disgust, fear, joy, neutral, sadness, surprise)
  sentiment : cardiffnlp/twitter-roberta-base-sentiment-latest -> P(neg, neu, pos)   (user messages only)
  lexicon   : VADER lexicon. negative-emotion word = token with VADER valence <= -1.0
              -> {r,p}_negw (count), {r,p}_negw_pct (per 100 words), {r,p}_vader (compound)
Texts are truncated to 2000 chars / 512 tokens for the transformers.

Usage: python score_emotion.py <pairs_chatgpt.pkl>   -> writes <pairs>_emo.pkl (English rows only)
"""
import sys, os, re, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

PAIRS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat_derived/pairs_chatgpt.pkl")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
EMO = "j-hartmann/emotion-english-distilroberta-base"
SENT = "cardiffnlp/twitter-roberta-base-sentiment-latest"
NEG_THRESH = -1.0


def run_model(name, texts, bs=64):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()
    labels = [mdl.config.id2label[i].lower() for i in range(mdl.config.num_labels)]
    texts = [t[:2000] if isinstance(t, str) and t.strip() else "." for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), len(labels)), dtype=np.float32)
    t0 = time.time()
    for k, i in enumerate(range(0, len(texts), bs)):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out[idx] = torch.softmax(mdl(**enc).logits.float(), -1).cpu().numpy()
        if k % 300 == 0:
            print(f"  {name.split('/')[1]}: {i:,}/{len(texts):,}  {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(out, columns=labels)


vader = SentimentIntensityAnalyzer()
NEGLEX = {w for w, v in vader.lexicon.items() if v <= NEG_THRESH}
WORD = re.compile(r"[a-z']+")


def lexicon(texts):
    rows = []
    for t in texts:
        t = t if isinstance(t, str) else ""
        toks = WORD.findall(t.lower()[:5000])
        n = sum(w in NEGLEX for w in toks)
        rows.append((n, 100 * n / max(len(toks), 1), vader.polarity_scores(t[:5000])["compound"]))
    return pd.DataFrame(rows, columns=["negw", "negw_pct", "vader"])


def score_unique(series, fn, prefix):
    uniq = pd.Series(series.dropna().unique())
    print(f"{prefix}: {len(uniq):,} unique texts", flush=True)
    s = fn(uniq.tolist())
    s.columns = [f"{prefix}{c}" for c in s.columns]
    s["_text"] = uniq.values
    return series.to_frame("_text").merge(s, on="_text", how="left").set_index(series.index).drop(columns="_text")


df = pd.read_pickle(PAIRS)
df = df[df.lang == "English"]
print(f"{len(df):,} English triples, {df.url.nunique():,} conversations", flush=True)

# user messages: prompt and reply share many texts (reply at turn k == prompt at turn k+1) -> score the union once
user = pd.concat([df.reply_text, df.prompt_text], keys=["r", "p"])
emo_u = score_unique(user, lambda t: run_model(EMO, t), "emo_")
sen_u = score_unique(user, lambda t: run_model(SENT, t), "sent_")
lex_u = score_unique(user, lexicon, "")
u = pd.concat([emo_u, sen_u, lex_u], axis=1)
res = pd.concat([u.loc["r"].add_prefix("r_"), u.loc["p"].add_prefix("p_")], axis=1)
a = score_unique(df.assistant_text, lambda t: run_model(EMO, t), "emo_")
res = res.join(a.add_prefix("a_"))
out = PAIRS.replace(".pkl", "_emo.pkl")
res.to_pickle(out)
print(res.describe().T.round(3).to_string())
print("->", out)
