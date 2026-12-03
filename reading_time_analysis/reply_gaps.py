"""Exploratory look at per-message timestamps in ShareChat (ChatGPT only).

Grok also has message_create_time, but in all but ~12 conversations every message
shares (within <1 s) the same stamp -- apparently the share/snapshot time -- so it
cannot measure reply latency and is excluded.

Builds assistant->user reply gaps, keeps only conversations whose timestamps look
like real send times, and plots reply gap vs. length of the assistant message.

Usage: python reply_gaps.py /path/to/ShareChat_csvs [out_dir]
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
WPM = 250            # skim-ish reading speed used for the "too fast to read" line
MAX_GAP = 30 * 60    # drop gaps > 30 min (user walked away)
MIN_SPAN = 2.0       # conversations whose whole span is < 2 s have share-time stamps
MIN_GAP = 0.5        # sub-second "replies" (~1e-4 s cluster) are system-inserted messages, not humans


def load(platform):
    cols = ["url", "message_index", "role", "plain_text", "message_create_time"]
    df = pd.read_csv(f"{DATA}/{platform}_results_final_language_filtered.csv",
                     usecols=cols, dtype={"plain_text": str})
    s = df.message_create_time
    if platform == "chatgpt":
        df["t"] = pd.to_numeric(s.astype(str).str.replace("ts:", "", regex=False), errors="coerce")
    else:
        df["t"] = pd.to_datetime(s, utc=True, format="ISO8601", errors="coerce").astype("int64") / 1e9
        df.loc[s.isna(), "t"] = np.nan
    df["words"] = df.plain_text.fillna("").str.split().str.len()
    df = df.sort_values(["url", "message_index"])
    g = df.groupby("url")
    df["gap"] = g.t.diff()
    df["prev_role"] = g.role.shift()
    df["prev_words"] = g.words.shift()
    conv = g.agg(span=("t", lambda x: x.max() - x.min()), has_neg=("gap", lambda d: (d < 0).any()),
                 has_nan=("t", lambda x: x.isna().any()))
    ok = conv.index[(conv.span >= MIN_SPAN) & ~conv.has_neg & ~conv.has_nan]
    print(f"{platform}: {conv.shape[0]:,} convs, {len(ok):,} with usable timestamps")
    df = df[df.url.isin(ok)]
    r = df[(df.role == "user") & (df.prev_role == "llm") & (df.gap >= MIN_GAP) & (df.gap < MAX_GAP)].copy()
    r["platform"] = platform
    return r[["platform", "url", "message_index", "gap", "prev_words", "words"]]


pairs = load("chatgpt")
pairs["read_s"] = pairs.prev_words / WPM * 60
pairs["too_fast"] = pairs.gap < pairs.read_s
pairs.to_csv(f"{OUT}/reply_pairs_clean.csv", index=False)

bins = [0, 50, 200, 500, 1000, 2000, np.inf]
pairs["len_bin"] = pd.cut(pairs.prev_words, bins, labels=["≤50", "51–200", "201–500", "501–1k", "1k–2k", ">2k"])
summ = pairs.groupby(["platform", "len_bin"], observed=True).agg(
    n=("gap", "size"), median_gap_s=("gap", "median"), median_read_s=("read_s", "median"),
    share_too_fast=("too_fast", "mean")).round(3)
print(summ.to_string())
summ.to_csv(f"{OUT}/reply_gap_by_length.csv")

blue = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
fig, ax = plt.subplots(figsize=(7.5, 5.2))
axes = [ax]
for ax, p, title in zip(axes, ["chatgpt"], ["ChatGPT"]):
    d = pairs[(pairs.platform == p) & (pairs.prev_words > 0)]
    ax.hexbin(d.prev_words, d.gap, xscale="log", yscale="log", gridsize=45, cmap=blue, mincnt=3, bins="log", linewidths=0)
    xb = np.logspace(0, np.log10(d.prev_words.max()), 25)
    mids = np.sqrt(xb[:-1] * xb[1:])
    med = d.groupby(pd.cut(d.prev_words, xb), observed=False).gap.median().values
    ax.plot(mids, med, color="#1a1a1a", lw=2, label="median reply gap")
    ax.plot(xb, xb / WPM * 60, color="#7a7a7a", lw=2, ls="--", label=f"time to read at {WPM} wpm")
    ax.set_title(f"{title}  (n = {len(d):,} replies)", loc="left", fontsize=11)
    ax.set_xlabel("words in preceding assistant message")
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)
axes[0].set_ylabel("seconds until user's next message")
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle("Reply gap vs. assistant message length (gaps under 30 min)", x=0.02, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT}/reply_gap_vs_length.png", dpi=150)
print("saved", f"{OUT}/reply_gap_vs_length.png")
