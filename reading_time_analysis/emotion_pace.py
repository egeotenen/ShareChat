"""Does the emotion of a user's own message predict their response pace? (English ChatGPT)

Response pace = gap = t2 - t1, where t1 = timestamp of the assistant message and t2 = timestamp
of the user's next message (built in build_pairs.py; 0.5 s <= gap < 30 min, clean conversations only).

Inputs (all index-aligned): pairs_chatgpt.pkl, pairs_chatgpt_emo.pkl (score_emotion.py),
                            pairs_chatgpt_clusters.pkl (cluster_messages.py), reply_topics.csv

Outcome: log(gap). Controls (CTRL): log words of assistant message / user reply / user prompt, log turn.
SEs clustered by conversation. Effects reported as % change in gap.

H4  emotion of the user's own message
    E1  gap ~ dominant emotion label of reply (ref: neutral) + CTRL
    E2  gap ~ P(emotion) of reply (ref: neutral) + CTRL + assistant P(emotion) + topic FE
    E3  E2 within conversation (conversation fixed effects, by demeaning)
    E4  same as E2/E3 for the user's previous message (the prompt)
    S   sentiment P(neg), P(pos) of reply, same three specs
H5  negative-emotion words in the user's own message (VADER lexicon, valence <= -1)
    N1  gap ~ any negative word + CTRL ;  N2 + topic FE ;  N3 within conversation
    N4  dose: log(1 + count) ;  N5 robustness: lexicon without "no"
Also: Spearman correlations (raw and partial, residualised on CTRL) between gap and each score.
"""
import sys, os, re, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat_derived")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
INK, MUTED, BLUE, RED, GRID = "#1a1a1a", "#7a7a7a", "#256abf", "#c0392b", "#e6e6e6"
EMOS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]           # ref: neutral
CTRL = "l_assistant_words + l_reply_words + l_prompt_words + l_turn"
A_CTRL = " + ".join(f"a_emo_{e}" for e in EMOS)

r = pd.read_pickle(f"{D}/pairs_chatgpt.pkl")
r = r.join(pd.read_pickle(f"{D}/pairs_chatgpt_emo.pkl"), how="inner")
r = r.join(pd.read_pickle(f"{D}/pairs_chatgpt_clusters.pkl"), how="inner")
tinfo = pd.read_csv(f"{OUT}/reply_topics.csv")
kw = tinfo[tinfo.method == "hdbscan"].set_index("topic").keywords
r["topic"] = r.hdb_topic.map(lambda t: f"T{t}: " + ", ".join(kw[t].split(", ")[:4]))
r["lgap"] = np.log(r.gap)
for c in ["assistant_words", "reply_words", "prompt_words"]:
    r[f"l_{c}"] = np.log1p(r[c])
r["l_turn"] = np.log(r.turn)
for p in ["r", "p", "a"]:
    cols = [f"{p}_emo_{e}" for e in EMOS + ["neutral"]]
    r[f"{p}_emo"] = r[cols].values.argmax(1)
    r[f"{p}_emo"] = np.array(EMOS + ["neutral"])[r[f"{p}_emo"]]
r["r_any_negw"] = (r.r_negw > 0).astype(float)
r["r_l_negw"] = np.log1p(r.r_negw)
# robustness: negative words excluding "no" (very common in instructions: "no, I meant ...")
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
NEGLEX = {w for w, v in SentimentIntensityAnalyzer().lexicon.items() if v <= -1.0} - {"no"}
WORD = re.compile(r"[a-z']+")
r["r_any_negw_noNo"] = r.reply_text.fillna("").str.lower().str[:5000].map(lambda t: float(any(w in NEGLEX for w in WORD.findall(t))))
top_neg = pd.Series([w for t in r.reply_text.fillna("").str.lower().str[:5000] for w in WORD.findall(t) if w in NEGLEX | {"no"}]).value_counts().head(25)
print(f"{len(r):,} replies, {r.url.nunique():,} conversations", flush=True)


def fit(formula, data):
    cols = [c for c in data.columns if re.search(rf"\b{re.escape(c)}\b", formula)]
    data = data.dropna(subset=cols)
    return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data.url.astype("category").cat.codes})


def within(formula_rhs, data, ycol="lgap"):
    """conversation fixed effects by demeaning all numeric regressors (convs with >= 2 replies)."""
    terms = [t.strip() for t in formula_rhs.split("+")]
    d = data[["url", ycol] + terms].dropna()
    d = d[d.groupby("url").url.transform("size") > 1].copy()
    num = [ycol] + terms
    d[num] = d[num] - d.groupby("url")[num].transform("mean")
    return fit(f"{ycol} ~ 0 + {formula_rhs}", d)


def pct(m, keys, spec):
    ci = m.conf_int().loc[keys]
    t = pd.DataFrame({"pct": (np.exp(m.params[keys]) - 1) * 100, "lo": (np.exp(ci[0]) - 1) * 100,
                      "hi": (np.exp(ci[1]) - 1) * 100, "p": m.pvalues[keys], "n": int(m.nobs)})
    t.index = [re.sub(r"^C\(.*\)\[T\.(.*)\]$", r"\1", k) for k in keys]
    t["spec"] = spec
    return t


res = {}
# ---- H4: emotion of user's own reply ----------------------------------------------------------
m = fit(f"lgap ~ C(r_emo, Treatment('neutral')) + {CTRL}", r)
e1 = pct(m, [k for k in m.params.index if k.startswith("C(r_emo")], "E1 label, between")
R = " + ".join(f"r_emo_{e}" for e in EMOS)
m = fit(f"lgap ~ {R} + {CTRL} + {A_CTRL} + C(topic)", r)
e2 = pct(m, [f"r_emo_{e}" for e in EMOS], "E2 prob, +asst emotion +topic FE")
m = within(f"{R} + {CTRL} + {A_CTRL}", r)
e3 = pct(m, [f"r_emo_{e}" for e in EMOS], "E3 prob, within-conversation")
res["H4 emotion of user's reply (t2 message), ref = neutral"] = pd.concat([e1, e2, e3])
Pp = " + ".join(f"p_emo_{e}" for e in EMOS)
m = fit(f"lgap ~ {Pp} + {CTRL} + {A_CTRL} + C(topic)", r)
p2 = pct(m, [f"p_emo_{e}" for e in EMOS], "E4 prob, +asst emotion +topic FE")
m = within(f"{Pp} + {CTRL} + {A_CTRL}", r)
p3 = pct(m, [f"p_emo_{e}" for e in EMOS], "E4 prob, within-conversation")
res["H4b emotion of user's previous message (prompt), ref = neutral"] = pd.concat([p2, p3])
S = "r_sent_negative + r_sent_positive"
s1 = pct(fit(f"lgap ~ {S} + {CTRL}", r), ["r_sent_negative", "r_sent_positive"], "S between")
s2 = pct(fit(f"lgap ~ {S} + {CTRL} + {A_CTRL} + C(topic)", r), ["r_sent_negative", "r_sent_positive"], "S +asst emotion +topic FE")
s3 = pct(within(f"{S} + {CTRL} + {A_CTRL}", r), ["r_sent_negative", "r_sent_positive"], "S within-conversation")
res["H4c sentiment of user's reply, ref = neutral"] = pd.concat([s1, s2, s3])
# ---- H5: negative emotion words ---------------------------------------------------------------
n1 = pct(fit(f"lgap ~ r_any_negw + {CTRL}", r), ["r_any_negw"], "N1 any neg word, between")
n2 = pct(fit(f"lgap ~ r_any_negw + {CTRL} + {A_CTRL} + C(topic)", r), ["r_any_negw"], "N2 any neg word, +topic FE")
n3 = pct(within(f"r_any_negw + {CTRL} + {A_CTRL}", r), ["r_any_negw"], "N3 any neg word, within-conv")
n4 = pct(fit(f"lgap ~ r_l_negw + {CTRL} + {A_CTRL} + C(topic)", r), ["r_l_negw"], "N4 log(1+count), +topic FE")
n4w = pct(within(f"r_l_negw + {CTRL} + {A_CTRL}", r), ["r_l_negw"], "N4 log(1+count), within-conv")
n5 = pct(fit(f"lgap ~ r_any_negw_noNo + {CTRL} + {A_CTRL} + C(topic)", r), ["r_any_negw_noNo"], "N5 excl. 'no', +topic FE")
n5w = pct(within(f"r_any_negw_noNo + {CTRL} + {A_CTRL}", r), ["r_any_negw_noNo"], "N5 excl. 'no', within-conv")
res["H5 negative-emotion words in user's reply"] = pd.concat([n1, n2, n3, n4, n4w, n5, n5w])

# ---- correlations -----------------------------------------------------------------------------
resid = smf.ols(f"lgap ~ {CTRL}", r).fit().resid
corr = []
for c in [f"r_emo_{e}" for e in EMOS + ["neutral"]] + ["r_sent_negative", "r_sent_positive", "r_vader", "r_negw", "r_negw_pct"]:
    x_res = smf.ols(f"{c} ~ {CTRL}", r).fit().resid
    rho, p = spearmanr(r[c], r.gap)
    prho, pp = spearmanr(x_res, resid)
    corr.append({"score": c, "spearman_rho": rho, "p": p, "partial_rho (ctrl lengths, turn)": prho, "p_partial": pp})
corr = pd.DataFrame(corr).set_index("score")

# ---- descriptives -----------------------------------------------------------------------------
def desc(col, data=r):
    g = data.groupby(col)
    return pd.DataFrame({"n": g.size(), "share": g.size() / len(data), "median_gap_s": g.gap.median(),
                         "median_reply_words": g.reply_words.median(), "median_asst_words": g.assistant_words.median()})

d_emo = desc("r_emo").sort_values("median_gap_s")
r["negw_bin"] = pd.cut(r.r_negw, [-1, 0, 1, 2, np.inf], labels=["0", "1", "2", "3+"])
d_neg = desc("negw_bin")
d_top = desc("topic").sort_values("n", ascending=False)
emo_by_topic = pd.crosstab(r.topic, r.r_emo, normalize="index")[EMOS + ["neutral"]]
d_top = d_top.join(emo_by_topic.add_prefix("share_"))
d_top["share_any_negw"] = r.groupby("topic").r_any_negw.mean()

# ---- figures ----------------------------------------------------------------------------------
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


specs = [("E1 label, between", MUTED, -0.22), ("E2 prob, +asst emotion +topic FE", "#7fa7d9", 0), ("E3 prob, within-conversation", BLUE, 0.22)]
t = res["H4 emotion of user's reply (t2 message), ref = neutral"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
dd = d_emo.loc[["neutral"] + EMOS].iloc[::-1]
ax.barh(range(len(dd)), dd.median_gap_s, color=[MUTED if i == "neutral" else BLUE for i in dd.index], height=0.6)
ax.set_yticks(range(len(dd)), [f"{i}  (n={n:,})" for i, n in zip(dd.index, dd.n)])
for y, v in enumerate(dd.median_gap_s):
    ax.text(v + 1, y, f"{v:.0f}s", va="center", fontsize=8.5, color=INK)
ax.set_xlabel("median t2 − t1 (seconds), raw")
ax.set_title("Raw: reply gap by emotion of the user's reply", loc="left", fontsize=11)
style(ax)
ax = axes[1]
for spec, col, off in specs:
    tt = t[t.spec == spec].reindex(EMOS)
    y = np.arange(len(EMOS)) + off
    ax.hlines(y, tt.lo, tt.hi, color=col, lw=2)
    ax.scatter(tt.pct, y, color=col, s=30, zorder=3, label=spec)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(EMOS)), EMOS)
ax.invert_yaxis()
ax.set_xlabel("% change in reply gap vs. neutral (95% CI)")
ax.set_title("Adjusted: controls for message lengths and turn", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
style(ax)
fig.text(0.01, 0.005, "E1: dominant label. E2/E3: P(emotion) 0→1. SE clustered by conversation. English ChatGPT replies.", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{OUT}/fig_emotion_pace.png", dpi=150)
plt.close(fig)

t = res["H5 negative-emotion words in user's reply"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axes[0]
ax.bar(range(len(d_neg)), d_neg.median_gap_s, color=[MUTED] + [RED] * 3, width=0.6)
ax.set_xticks(range(len(d_neg)), [f"{i}\n(n={n:,})" for i, n in zip(d_neg.index, d_neg.n)])
for x, v in enumerate(d_neg.median_gap_s):
    ax.text(x, v + 1, f"{v:.0f}s", ha="center", fontsize=8.5)
ax.set_xlabel("negative-emotion words in the user's reply")
ax.set_ylabel("median t2 − t1 (s)")
ax.set_title("Raw", loc="left", fontsize=11)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax = axes[1]
y = np.arange(len(t))
col = [RED if p < 0.01 else MUTED for p in t.p]
ax.hlines(y, t.lo, t.hi, color=col, lw=2)
ax.scatter(t.pct, y, color=col, s=30, zorder=3)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(y, t.spec, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("% change in reply gap (95% CI)")
ax.set_title("Adjusted (red = p < .01)", loc="left", fontsize=11)
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_negwords_pace.png", dpi=150)
plt.close(fig)

dt = d_top.sort_values("median_gap_s")
fig, ax = plt.subplots(figsize=(8, 0.27 * len(dt) + 1.2))
ax.barh(range(len(dt)), dt.median_gap_s, color=BLUE, height=0.65)
ax.set_yticks(range(len(dt)), [f"{i[:55]}  (n={n:,})" for i, n in zip(dt.index, dt.n)], fontsize=7.5)
ax.set_xlabel("median t2 − t1 (s)")
ax.set_title("Reply gap by topic of the user's reply (UMAP + HDBSCAN + c-TF-IDF)", loc="left", fontsize=11)
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_reply_topics_pace.png", dpi=150)
plt.close(fig)

# ---- write ------------------------------------------------------------------------------------
from sklearn.metrics import adjusted_rand_score
with open(f"{OUT}/results_emotion_pace.md", "w") as f:
    f.write("# Emotion of users' own messages vs. response pace (English ChatGPT)\n\n")
    f.write(f"Response pace = t2 − t1 (user message time − preceding assistant message time). n = {len(r):,} replies, "
            f"{r.url.nunique():,} conversations. Median gap {r.gap.median():.1f} s.\n\n")
    f.write(f"Topic partitions: HDBSCAN {r.hdb_topic.nunique()} topics, KMeans {r.km_topic.nunique()} clusters; "
            f"ARI = {adjusted_rand_score(r.hdb_topic, r.km_topic):.3f}\n\n")
    for k, tt in res.items():
        f.write(f"## {k}: % change in reply gap\n\n{tt.round(4).to_markdown()}\n\n")
    f.write(f"## Spearman correlations with gap (raw and partial)\n\n{corr.round(4).to_markdown()}\n\n")
    f.write(f"## Descriptives: dominant emotion of reply\n\n{d_emo.round(3).to_markdown()}\n\n")
    f.write(f"## Descriptives: negative-emotion word count in reply\n\n{d_neg.round(3).to_markdown()}\n\n")
    f.write(f"## Most frequent negative lexicon words in replies\n\n{top_neg.to_frame('count').to_markdown()}\n\n")
    f.write(f"## Descriptives: reply topics (HDBSCAN)\n\n{d_top.round(3).to_markdown()}\n\n")
    f.write(f"## Emotion label distribution\n\nreply: {r.r_emo.value_counts(normalize=True).round(3).to_dict()}\n\n"
            f"prompt: {r.p_emo.value_counts(normalize=True).round(3).to_dict()}\n\n"
            f"assistant: {r.a_emo.value_counts(normalize=True).round(3).to_dict()}\n")
print(open(f"{OUT}/results_emotion_pace.md").read()[:9000])
