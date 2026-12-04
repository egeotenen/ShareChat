"""Build one row per (user prompt -> assistant answer -> user reply) triple for ChatGPT,
with reply gap, lengths, and cleaned intent labels. Applies the same timestamp cleaning
as reply_gaps.py. Writes a pickle (text included) outside the repo."""
import sys, os, numpy as np, pandas as pd
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat")
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{DATA}/derived/pairs_chatgpt.pkl"
VALID = {"specific_info","computer_programming","tutoring_or_teaching","other","mathematical_calculation",
 "write_fiction","argument_or_summary_generation","create_an_image","edit_or_critique_provided_text",
 "greetings_and_chitchat","unclear","relationships_and_personal_reflection","data_analysis",
 "health_fitness_beauty_or_self_care","how_to_advice","analyze_an_image","translation",
 "personal_writing_or_communication","purchasable_products","asking_about_the_model","cooking_and_recipes",
 "games_and_role_play","creative_ideation","generate_or_retrieve_other_media"}
ALIAS = {"translate":"translation","create_or_retrieve_other_media":"generate_or_retrieve_other_media"}

CSV = f"{DATA}/chatgpt_results_final_language_filtered.csv"
COLS = ["url","message_index","role","plain_text","model","message_create_time","detected_language_final","topic"]
hdr = pd.read_csv(CSV, nrows=0).columns
df = pd.read_csv(CSV, usecols=[c for c in COLS if c in hdr], dtype={"plain_text":str})
if "topic" not in df:   # public release has no intent labels; topics come from topics.py / emotion_pace.py
    df["topic"] = np.nan
df["t"] = pd.to_numeric(df.message_create_time.astype(str).str.replace("ts:","",regex=False), errors="coerce")
df["words"] = df.plain_text.fillna("").str.split().str.len()
tp = df.topic.astype(str).str.strip().str.strip("*").str.strip().replace(ALIAS)
df["intent"] = tp.where(tp.isin(VALID))
df = df.sort_values(["url","message_index"]).reset_index(drop=True)
g = df.groupby("url")
df["gap"] = g.t.diff()
conv = g.agg(span=("t", lambda x: x.max()-x.min()), has_neg=("gap", lambda d:(d<0).any()),
             has_nan=("t", lambda x: x.isna().any()), n_msgs=("t","size"))
ok = conv.index[(conv.span>=2) & ~conv.has_neg & ~conv.has_nan]
df = df[df.url.isin(ok)].reset_index(drop=True)
g = df.groupby("url")
# conversation-level intent = most common valid user intent
conv_intent = df.dropna(subset=["intent"]).groupby("url").intent.agg(lambda s: s.value_counts().index[0])
for k in ["role","plain_text","words","intent"]:
    df[f"a_{k}"] = g[k].shift(1)    # assistant message being "read"
    df[f"p_{k}"] = g[k].shift(2)    # user prompt that elicited it
r = df[(df.role=="user") & (df.a_role=="llm") & (df.p_role=="user") & (df.gap>=0.5) & (df.gap<1800)].copy()
r = r.rename(columns={"plain_text":"reply_text","words":"reply_words","intent":"reply_intent","a_plain_text":"assistant_text",
                      "a_words":"assistant_words","p_plain_text":"prompt_text","p_words":"prompt_words","p_intent":"prompt_intent",
                      "detected_language_final":"lang"})
r["conv_intent"] = r.url.map(conv_intent)
r["turn"] = (r.message_index+1)//2
keep = ["url","message_index","turn","model","lang","gap","prompt_text","assistant_text","reply_text","prompt_words",
        "assistant_words","reply_words","prompt_intent","reply_intent","conv_intent"]
r[keep].to_pickle(OUT)
print(f"{len(r):,} reply triples from {r.url.nunique():,} conversations -> {OUT}")
print("prompt_intent coverage:", f"{r.prompt_intent.notna().mean():.1%}", " conv_intent coverage:", f"{r.conv_intent.notna().mean():.1%}")
print(r.conv_intent.value_counts().to_string())
