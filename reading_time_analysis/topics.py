"""Unsupervised conversation topics with BERTopic. Each conversation is represented by
its user prompts (concatenated, first ~1500 chars), embedded with the multilingual
paraphrase-multilingual-MiniLM-L12-v2 model. Writes <pairs>_topics.pkl (url -> topic)
and a topic-info CSV."""
import sys, os, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from hdbscan import HDBSCAN
PAIRS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat/derived/pairs_chatgpt.pkl")
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "."
df = pd.read_pickle(PAIRS).sort_values(["url", "message_index"])
docs = df.groupby("url").prompt_text.apply(lambda s: " \n".join(map(str, s))[:1500])
print(f"{len(docs):,} conversations", flush=True)
emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                          device="mps").encode(docs.tolist(), batch_size=128, show_progress_bar=True)
np.save(PAIRS.replace(".pkl", "_emb.npy"), emb)
tm = BERTopic(
    umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42),
    hdbscan_model=HDBSCAN(min_cluster_size=150, min_samples=10, metric="euclidean", prediction_data=True),
    vectorizer_model=CountVectorizer(stop_words="english", min_df=10, max_df=0.5, ngram_range=(1, 2)),
    nr_topics=40, calculate_probabilities=False, verbose=True)
topics, _ = tm.fit_transform(docs.tolist(), emb)
# assign outliers (-1) to nearest topic so every conversation has one
topics = tm.reduce_outliers(docs.tolist(), topics, strategy="embeddings", embeddings=emb)
tm.update_topics(docs.tolist(), topics=topics, vectorizer_model=CountVectorizer(stop_words="english", min_df=10, max_df=0.5, ngram_range=(1, 2)))
info = tm.get_topic_info()
info["keywords"] = info.Topic.map(lambda t: ", ".join(w for w, _ in tm.get_topic(t)[:10]))
info[["Topic", "Count", "keywords"]].to_csv(f"{OUTDIR}/bertopic_topics.csv", index=False)
pd.DataFrame({"url": docs.index, "bertopic": topics}).to_pickle(PAIRS.replace(".pkl", "_topics.pkl"))
print(info[["Topic", "Count", "keywords"]].to_string(max_colwidth=90))
