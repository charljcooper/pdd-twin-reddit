import streamlit as st

DEFAULT_K = 9
import pandas as pd
import numpy as np

from gensim import corpora
from gensim.models import LdaModel

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title="Reddit Parkinson's Discourse Overview: Topics & Sentiment", layout="wide")

TEXT_COL = "extra_cleaned_text"


@st.cache_data(show_spinner=False)
def load_csv(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


@st.cache_resource(show_spinner=False)
def get_vader() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def _tokenize(text: str) -> list[str]:
    # Matches codebook approach: split on whitespace after cleaning is already applied.
    return [t for t in str(text).split() if len(t) >= 2 and t.isalpha()]


@st.cache_resource(show_spinner=False)
def fit_gensim_lda_cached(
    texts_tuple: tuple[str, ...],
    num_topics: int,
    no_below: int,
    no_above: float,
    passes: int,
    random_state: int,
):
    # Build tokens
    tokens = [_tokenize(t) for t in texts_tuple]

    dictionary = corpora.Dictionary(tokens)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above)

    corpus = [dictionary.doc2bow(toks) for toks in tokens]

    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=random_state,
        passes=passes,
        alpha="auto",
        per_word_topics=True,
    )

    return lda, dictionary, corpus


def doc_topic_matrix(lda: LdaModel, corpus, num_topics: int) -> np.ndarray:
    # Soft topic proportions per document (minimum_probability=0 gives full K-length vector)
    # Fit defined k=9
    mat = np.zeros((len(corpus), num_topics), dtype=float)
    for i, dist in enumerate(lda.get_document_topics(corpus, minimum_probability=0)):
        for topic_id, prob in dist:
            mat[i, topic_id] = prob
    return mat


def top_words_for_topic_gensim(lda: LdaModel, topic_idx: int, n_top_words: int):
    # Returns words and weights suitable for wordcloud
    pairs = lda.show_topic(topic_idx, topn=n_top_words)  # [(word, prob), ...]
    words = [w for w, _ in pairs]
    weights = [float(p) for _, p in pairs]
    return np.array(words), np.array(weights)


def render_wordcloud(words, weights):
    freqs = {w: float(s) for w, s in zip(words, weights)}
    wc = WordCloud(width=1000, height=500, background_color="white")
    wc.generate_from_frequencies(freqs)

    fig = plt.figure(figsize=(12, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    return fig


@st.cache_data(show_spinner=False)
def compute_vader_scores_cached(texts_tuple: tuple[str, ...]):
    vader = get_vader()
    return [vader.polarity_scores(t)["compound"] for t in texts_tuple]


# ---------------- UI ----------------
if 'num_topics' in globals() and num_topics != DEFAULT_K:
    st.warning("â ï¸ Exploratory mode: topic count differs from report (k â  9)")

st.title("Reddit Parkinson's Discourse Overview: Topics & Sentiment")
st.caption(
    "Please upload the Reddit CSV. The dashboard allows exploration of topics and sentiments felt throughout the r/Parkinsons subreddit."
    "This dashboard fits **Gensim LDA** (matching codebook) and computes **VADER** sentiment. "
    "Text field: extra_cleaned_text."
)

uploaded = st.file_uploader("Please upload the Reddit CSV", type=["csv"])

if uploaded is None:
    st.info("Please upload the CSV to begin.")
    st.stop()

df = load_csv(uploaded)

if TEXT_COL not in df.columns:
    st.error(f"Missing required text column: '{TEXT_COL}'")
    st.write("Columns found:", list(df.columns))
    st.stop()

# Parse datetime if present
if "created_datetime" in df.columns:
    df["created_datetime"] = pd.to_datetime(df["created_datetime"], errors="coerce")

with st.sidebar:
    st.header("Controls")

    # Filters
    min_len = st.slider("Minimum text length", 0, 500, 10, 5)

    if "lang" in df.columns:
        langs = sorted([x for x in df["lang"].dropna().unique()])
        default_lang = ["en"] if "en" in langs else (langs[:1] if langs else [])
        lang_filter = st.multiselect("Language(s)", langs, default=default_lang)
    else:
        lang_filter = []

    st.divider()
    st.subheader("Topic Modelling (Gensim LDA)")

    # Defaults are locked to match codebook
    num_topics = st.slider("Number of topics (k)", 2, 20, 9, 1)
    topn_words = st.slider("Top words per topic", 5, 30, 12, 1)

    with st.expander("Advanced LDA settings (match codebook defaults)", expanded=False):
        no_below = st.slider("no_below (min docs containing term)", 1, 50, 5, 1)
        no_above = st.slider("no_above (max doc proportion)", 0.50, 1.00, 0.95, 0.01)
        passes = st.slider("passes", 1, 30, 10, 1)
        random_state = st.number_input("Random seed", value=42, step=1)

    st.divider()
    show_sentiment = st.checkbox("Compute and show sentiment (VADER)", value=True)

# -------- Filtering --------
df_f = df.copy()
df_f[TEXT_COL] = df_f[TEXT_COL].fillna("").astype(str)
df_f = df_f[df_f[TEXT_COL].str.len() >= min_len]

if lang_filter and "lang" in df_f.columns:
    df_f = df_f[df_f["lang"].isin(lang_filter)]

st.markdown(f"**Rows loaded:** {len(df):,}  |  **Rows after filters:** {len(df_f):,}")

if len(df_f) < 50:
    st.warning("Not enough text after filtering to fit LDA. Reduce filters.")
    st.stop()

# Sample size based on filtered size (keep for responsiveness; set to max for best alignment with report)
max_sample = int(min(30000, len(df_f)))
default_sample = int(min(2000, len(df_f)))

sample_n = st.sidebar.slider(
    "Sample size (used for LDA & sentiment)",
    min_value=200,
    max_value=max_sample,
    value=default_sample,
    step=200,
)

df_m = df_f.sample(n=min(sample_n, len(df_f)), random_state=int(random_state)).copy()
texts_tuple = tuple(df_m[TEXT_COL].tolist())
st.markdown(f"**Rows used for modelling (sample):** {len(df_m):,}")

# -------- Fit Gensim LDA (cached) --------
with st.spinner("Fitting Gensim LDA topics..."):
    lda, dictionary, corpus = fit_gensim_lda_cached(
        texts_tuple=texts_tuple,
        num_topics=int(num_topics),
        no_below=int(no_below),
        no_above=float(no_above),
        passes=int(passes),
        random_state=int(random_state),
    )
    dt = doc_topic_matrix(lda, corpus, int(num_topics))

# Topic prevalence (SOFT, matching codebook-style interpretation)
topic_share = pd.DataFrame(
    {
        "topic": np.arange(int(num_topics)),
        "share": dt.mean(axis=0),
    }
).sort_values("topic")

# For exploration: hard assignment for per-doc display (argmax), plus probability
topic_assign = dt.argmax(axis=1)
df_m = df_m.reset_index(drop=True)
df_m["topic"] = topic_assign
df_m["topic_prob"] = dt.max(axis=1)

col1, col2 = st.columns([1.1, 0.9])

with col1:
    st.subheader("Topic prevalence (soft proportions, sample)")
    fig = plt.figure(figsize=(8, 4))
    plt.bar(topic_share["topic"].astype(str), topic_share["share"])
    plt.xlabel("Topic")
    plt.ylabel("Mean topic probability")
    st.pyplot(fig, clear_figure=True)

with col2:
    st.subheader("Top words per topic")
    rows = []
    for t in range(int(num_topics)):
        words, _ = top_words_for_topic_gensim(lda, t, int(topn_words))
        rows.append({"topic": t, "top_words": ", ".join(words)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

st.divider()
st.subheader("Explore a topic!")

sel_topic = st.selectbox("Select topic", list(range(int(num_topics))), index=0)
words, weights = top_words_for_topic_gensim(lda, int(sel_topic), int(topn_words))

wc_col, ex_col = st.columns([1.0, 1.2])

with wc_col:
    st.markdown("**Topic word cloud (weighted by topic-word probability)**")
    st.pyplot(render_wordcloud(words, weights), clear_figure=True)

with ex_col:
    st.markdown("**Example comments (highest topic probability)**")
    ex = df_m[df_m["topic"] == int(sel_topic)].sort_values("topic_prob", ascending=False)

    show_cols = [c for c in ["post_id", "comment_id", "score", "created_datetime", TEXT_COL, "topic_prob"] if c in ex.columns]
    st.dataframe(ex[show_cols].head(20), use_container_width=True)

# -------- Sentiment --------
if show_sentiment:
    st.divider()
    st.subheader("Sentiment (VADER)")

    with st.spinner("Computing VADER sentiment for sampled comments..."):
        df_m["vader_compound"] = compute_vader_scores_cached(texts_tuple)

    s1, s2 = st.columns([1.0, 1.0])

    with s1:
        st.markdown("**Distribution of VADER compound scores (sample)**")
        fig2 = plt.figure(figsize=(8, 4))
        plt.hist(df_m["vader_compound"], bins=30)
        plt.xlabel("VADER compound (-1 to 1)")
        plt.ylabel("Frequency")
        st.pyplot(fig2, clear_figure=True)

    with s2:
        st.markdown("**Average sentiment by topic (sample)**")
        topic_sent = df_m.groupby("topic")["vader_compound"].mean().reset_index()

        fig3 = plt.figure(figsize=(8, 4))
        plt.bar(topic_sent["topic"].astype(str), topic_sent["vader_compound"])
        plt.xlabel("Topic")
        plt.ylabel("Mean VADER compound")
        st.pyplot(fig3, clear_figure=True)

    if "created_datetime" in df_m.columns and df_m["created_datetime"].notna().any():
        st.markdown("**Sentiment over time (monthly, sample)**")
        tmp = df_m.dropna(subset=["created_datetime"]).copy()
        tmp["month"] = tmp["created_datetime"].dt.to_period("M").dt.to_timestamp()
        monthly = tmp.groupby("month")["vader_compound"].mean().reset_index()

        fig4 = plt.figure(figsize=(10, 4))
        plt.plot(monthly["month"], monthly["vader_compound"])
        plt.xlabel("Month")
        plt.ylabel("Mean VADER compound")
        st.pyplot(fig4, clear_figure=True)
    else:
        st.info("created_datetime not available/parsable; skipping sentiment-over-time panel.")

st.caption(
    "Notes: For the curious minds, Topics are fitted with **Gensim LdaModel** using Dictionary.filter_extremes(no_below/no_above) and soft prevalence (mean topic probability). "
    "For closest alignment with your report, set **Sample size** to the maximum and keep the advanced defaults (no_below=5, no_above=0.95, passes=10, seed=42)."
)
