"""Topic modelling + clustering of users' own reply messages (English ChatGPT triples).

Each user reply (the message sent at t2) is represented by its sentence embedding
(sentence-transformers/all-MiniLM-L6-v2, first 1000 chars). Two partitions:

  1. BERTopic-style topic model: UMAP (5-d, cosine) -> HDBSCAN -> outliers assigned to the
     nearest topic centroid -> class-based TF-IDF (c-TF-IDF) keywords per topic.
     (Implemented directly because the bertopic package does not import in this env.)
  2. KMeans (k=20) on the L2-normalised embeddings, labelled with the same c-TF-IDF.

Agreement between the two is reported as the adjusted Rand index.

Usage: python cluster_messages.py <pairs_chatgpt.pkl> [out_dir]
  writes <pairs>_clusters.pkl (index-aligned: hdb_topic, km_topic) and <out_dir>/reply_topics.csv
"""
import sys, os, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize
from umap import UMAP
from hdbscan import HDBSCAN

PAIRS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/ShareChat_derived/pairs_chatgpt.pkl")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
K = 20

df = pd.read_pickle(PAIRS)
df = df[df.lang == "English"]
texts = df.reply_text.fillna("").str[:1000]
uniq = pd.Series(texts.unique())
print(f"{len(df):,} replies, {len(uniq):,} unique texts", flush=True)

emb_path = PAIRS.replace(".pkl", "_reply_emb.npy")
if os.path.exists(emb_path):
    emb = np.load(emb_path)
else:
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="mps").encode(
        uniq.tolist(), batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    np.save(emb_path, emb)

print("UMAP ...", flush=True)
red = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42, low_memory=True).fit_transform(emb)
print("HDBSCAN ...", flush=True)
hdb = HDBSCAN(min_cluster_size=400, min_samples=20, metric="euclidean", core_dist_n_jobs=4).fit_predict(red)
print(f"  {hdb.max()+1} clusters, {np.mean(hdb==-1):.1%} outliers", flush=True)
# reassign outliers to nearest topic centroid in embedding space
cent = normalize(np.vstack([emb[hdb == k].mean(0) for k in range(hdb.max() + 1)]))
out_idx = np.where(hdb == -1)[0]
hdb[out_idx] = (emb[out_idx] @ cent.T).argmax(1)
print("KMeans ...", flush=True)
km = KMeans(n_clusters=K, n_init=4, random_state=42).fit_predict(emb)
print(f"ARI(HDBSCAN topics, KMeans) = {adjusted_rand_score(hdb, km):.3f}", flush=True)


def ctfidf(labels, docs, n=8):
    """class-based TF-IDF (Grootendorst 2022): tf of word in class * log(1 + avg words per class / word freq)."""
    cls = pd.Series(docs).groupby(labels).apply(" ".join)
    cv = CountVectorizer(stop_words="english", min_df=5, max_df=0.5, ngram_range=(1, 2), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = cv.fit_transform(cls.values).astype(float)
    tf = normalize(X, norm="l1")
    A = X.sum() / X.shape[0]
    idf = np.log(1 + A / np.asarray(X.sum(0)).ravel())
    W = tf.multiply(idf).tocsr()
    vocab = np.array(cv.get_feature_names_out())
    return {c: ", ".join(vocab[np.asarray(W[i].todense()).ravel().argsort()[::-1][:n]]) for i, c in enumerate(cls.index)}


rows = []
for name, lab in [("hdbscan", hdb), ("kmeans", km)]:
    kw = ctfidf(lab, uniq.tolist())
    for c, cnt in pd.Series(lab).value_counts().items():
        ex = uniq[lab == c].sample(3, random_state=0).str.replace(r"\s+", " ", regex=True).str[:80].tolist()
        rows.append({"method": name, "topic": c, "n_unique_texts": cnt, "keywords": kw[c], "examples": " | ".join(ex)})
info = pd.DataFrame(rows)
info.to_csv(f"{OUT}/reply_topics.csv", index=False)
print(info.drop(columns="examples").to_string(max_colwidth=90))

m = pd.DataFrame({"_t": uniq, "hdb_topic": hdb, "km_topic": km})
res = texts.to_frame("_t").merge(m, on="_t", how="left").set_index(df.index).drop(columns="_t")
res.to_pickle(PAIRS.replace(".pkl", "_clusters.pkl"))
print("->", PAIRS.replace(".pkl", "_clusters.pkl"))
