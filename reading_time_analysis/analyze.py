"""Does reply speed change with conversation category and with sentiment?

Inputs (from build_pairs.py, sentiment.py, topics.py):
  pairs_chatgpt.pkl, pairs_chatgpt_sent.pkl, pairs_chatgpt_topics.pkl, bertopic_topics.csv

Outcome: log(seconds between assistant message and the user's next message).
Controls: log words of assistant message, of the user's reply, of the prompt, log turn.
SEs clustered by conversation. Coefficients reported as % change in reply gap.

Models
  M1 intent   : gap ~ prompt intent (ref: specific_info) + controls
  M2 bertopic : gap ~ BERTopic topic (ref: largest topic) + controls
  M3 sentiment: gap ~ assistant P(neg), P(pos) + prompt P(neg), P(pos) + controls
  M4 sentiment, within-conversation: M3 with conversation fixed effects
     (compares turns of the same conversation -> removes user-level speed differences)
Secondary outcome: share of replies faster than reading the assistant message at 250 wpm,
  among assistant messages with >= 200 words.
"""
import sys, os, numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat/derived")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
INK, MUTED, BLUE, RED = "#1a1a1a", "#7a7a7a", "#256abf", "#c0392b"

r = pd.read_pickle(f"{D}/pairs_chatgpt.pkl")
r = r.join(pd.read_pickle(f"{D}/pairs_chatgpt_sent.pkl"))
r = r.merge(pd.read_pickle(f"{D}/pairs_chatgpt_topics.pkl"), on="url", how="left")
tinfo = pd.read_csv(f"{OUT}/bertopic_topics.csv").set_index("Topic")
r["topic_label"] = r.bertopic.map(lambda t: f"T{t}: " + ", ".join(tinfo.loc[t, "keywords"].split(", ")[:4]))
r["lgap"] = np.log(r.gap)
for c in ["assistant_words", "reply_words", "prompt_words"]:
    r[f"l_{c}"] = np.log1p(r[c])
r["l_turn"] = np.log(r.turn)
r["too_fast"] = (r.gap < r.assistant_words / 250 * 60).astype(float)
for p in ["a", "p"]:
    r[f"{p}_sent"] = np.array(["negative", "neutral", "positive"])[r[[f"{p}_neg", f"{p}_neu", f"{p}_pos"]].values.argmax(1)]
CTRL = "l_assistant_words + l_reply_words + l_prompt_words + l_turn"


def fit(formula, data):
    data = data.dropna(subset=[c for c in data.columns if c in formula])
    return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data.url.astype("category").cat.codes})


def pct_table(m, prefix):
    keep = [k for k in m.params.index if k.startswith(prefix)]
    ci = m.conf_int().loc[keep]
    t = pd.DataFrame({"pct": (np.exp(m.params[keep]) - 1) * 100, "lo": (np.exp(ci[0]) - 1) * 100,
                      "hi": (np.exp(ci[1]) - 1) * 100, "p": m.pvalues[keep]})
    t.index = t.index.str.extract(r"\[T\.(.*)\]", expand=False).fillna(pd.Series(t.index, index=t.index))
    return t


def describe(col):
    g = r.groupby(col)
    long_ = r[r.assistant_words >= 200].groupby(col).too_fast.mean()
    return pd.DataFrame({"n": g.size(), "convs": g.url.nunique(), "median_gap_s": g.gap.median(),
                         "median_asst_words": g.assistant_words.median(), "too_fast_long_msgs": long_}).round(3)


def dotplot(t, title, fname, n=None):
    t = t.sort_values("pct")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.4))
    y = np.arange(len(t))
    col = [BLUE if p < 0.01 else MUTED for p in t.p]
    ax.hlines(y, t.lo, t.hi, color=col, lw=2)
    ax.scatter(t.pct, y, color=col, s=36, zorder=3)
    ax.axvline(0, color=INK, lw=1)
    lab = [f"{i}  (n={n[i]:,})" if n is not None and i in n else i for i in t.index]
    ax.set_yticks(y, lab, fontsize=8.5)
    ax.set_xlabel("% difference in reply gap vs. reference (controls: message lengths, turn)")
    ax.set_title(title, loc="left", fontsize=11)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    fig.text(0.01, 0.005, "blue = p < .01, gray = n.s.; bars = 95% CI, SE clustered by conversation", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)


res = {}
# M1 intent
d1 = r[r.prompt_intent.notna()]
m1 = fit(f"lgap ~ C(prompt_intent, Treatment('specific_info')) + {CTRL}", d1)
res["intent"] = pct_table(m1, "C(prompt_intent")
dotplot(res["intent"], "Reply speed by prompt intent (ref: specific_info)", "fig_intent.png", d1.prompt_intent.value_counts())
# M2 BERTopic
ref = r.topic_label.value_counts().index[0]
m2 = fit(f"lgap ~ C(topic_label, Treatment({ref!r})) + {CTRL}", r)
res["bertopic"] = pct_table(m2, "C(topic_label")
dotplot(res["bertopic"], f"Reply speed by BERTopic topic (ref: {ref})", "fig_bertopic.png", r.topic_label.value_counts())
# M3 / M4 sentiment (probabilities scaled to 0-1; coef = going from 0 to 1)
m3 = fit(f"lgap ~ a_neg + a_pos + p_neg + p_pos + {CTRL}", r)
fe = r[["url", "lgap", "a_neg", "a_pos", "p_neg", "p_pos", "l_assistant_words", "l_reply_words", "l_prompt_words", "l_turn"]].dropna()
fe = fe[fe.groupby("url").url.transform("size") > 1]
num = fe.columns.drop("url")
fe[num] = fe[num] - fe.groupby("url")[num].transform("mean")
m4 = fit(f"lgap ~ 0 + a_neg + a_pos + p_neg + p_pos + {CTRL}", fe)
sent = pd.concat({"between (M3)": pct_table(m3, "a_").pipe(lambda t: pd.concat([t, pct_table(m3, "p_")])),
                  "within-conversation (M4)": pct_table(m4, "a_").pipe(lambda t: pd.concat([t, pct_table(m4, "p_")]))})
res["sentiment"] = sent

# Sentiment cross-tab descriptives
st = r.groupby(["a_sent", "p_sent"]).agg(n=("gap", "size"), median_gap_s=("gap", "median"))
st["too_fast_long_msgs"] = r[r.assistant_words >= 200].groupby(["a_sent", "p_sent"]).too_fast.mean()

fig, ax = plt.subplots(figsize=(7.5, 3.6))
rows = [(m, k) for m in sent.index.levels[0] for k in ["a_neg", "a_pos", "p_neg", "p_pos"]]
names = {"a_neg": "assistant msg negative", "a_pos": "assistant msg positive", "p_neg": "user prompt negative", "p_pos": "user prompt positive"}
for j, (m, color, off) in enumerate([("between (M3)", MUTED, -0.15), ("within-conversation (M4)", BLUE, 0.15)]):
    t = sent.loc[m].loc[["a_neg", "a_pos", "p_neg", "p_pos"]]
    y = np.arange(4) + off
    ax.hlines(y, t.lo, t.hi, color=color, lw=2)
    ax.scatter(t.pct, y, color=color, s=36, zorder=3, label=m)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(4), [names[k] for k in ["a_neg", "a_pos", "p_neg", "p_pos"]])
ax.invert_yaxis()
ax.set_xlabel("% change in reply gap, P(sentiment) 0 → 1 (ref: neutral)")
ax.set_title("Reply speed by sentiment", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="lower right")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="x", alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_sentiment.png", dpi=150)

with open(f"{OUT}/results.md", "w") as f:
    f.write("# Reply speed by category and sentiment (ChatGPT)\n\n")
    f.write(f"n = {len(r):,} replies, {r.url.nunique():,} conversations\n\n")
    for k, t in res.items():
        f.write(f"## {k}: % change in reply gap\n\n{t.round(3).to_markdown()}\n\n")
    f.write(f"## descriptives: intent\n\n{describe('prompt_intent').sort_values('median_gap_s').to_markdown()}\n\n")
    f.write(f"## descriptives: BERTopic\n\n{describe('topic_label').sort_values('median_gap_s').to_markdown()}\n\n")
    f.write(f"## descriptives: sentiment (assistant x prompt)\n\n{st.round(3).to_markdown()}\n\n")
    f.write(f"## sentiment label distribution\n\nassistant: {r.a_sent.value_counts(normalize=True).round(3).to_dict()}\n\n"
            f"prompt: {r.p_sent.value_counts(normalize=True).round(3).to_dict()}\n")
print(open(f"{OUT}/results.md").read()[:6000])
print("R2:", round(m1.rsquared, 3), round(m2.rsquared, 3), round(m3.rsquared, 3), round(m4.rsquared, 3))
