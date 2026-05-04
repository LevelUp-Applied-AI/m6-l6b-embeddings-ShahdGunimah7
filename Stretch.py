import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel
import torch
import gensim.downloader as api


SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = "stretch_outputs"
os.makedirs(OUT_DIR, exist_ok=True)


WORD_CATEGORIES = {
    "countries": [
        "jordan", "egypt", "syria", "iraq", "france", "germany", "italy", "spain",
        "china", "japan", "india", "brazil", "canada", "mexico", "russia", "turkey",
        "lebanon", "iran", "norway", "sweden", "australia", "argentina", "chile",
        "morocco", "tunisia", "pakistan", "greece", "poland", "ireland", "portugal",
        "thailand", "vietnam", "kenya", "nigeria", "ghana", "peru", "cuba", "korea",
        "finland", "denmark"
    ],
    "sports": [
        "football", "basketball", "tennis", "cricket", "baseball", "golf", "soccer",
        "hockey", "boxing", "cycling", "swimming", "running", "skiing", "rugby",
        "volleyball", "wrestling", "athletics", "stadium", "coach", "player",
        "tournament", "league", "goal", "score", "match", "team", "race", "medal",
        "champion", "referee", "fitness", "training", "defense", "offense",
        "competition", "winner", "season", "olympic", "fan", "club"
    ],
    "business": [
        "money", "bank", "market", "stock", "trade", "profit", "loss", "company",
        "business", "finance", "investment", "investor", "economy", "economic",
        "inflation", "tax", "price", "sales", "revenue", "cost", "budget",
        "capital", "loan", "credit", "debt", "growth", "industry", "consumer",
        "currency", "exchange", "fund", "asset", "share", "contract", "corporate",
        "startup", "merger", "retail", "export", "import"
    ],
    "technology": [
        "computer", "software", "hardware", "internet", "network", "data", "database",
        "algorithm", "python", "java", "code", "programming", "server", "cloud",
        "robot", "digital", "device", "mobile", "phone", "app", "application",
        "website", "security", "encryption", "machine", "learning", "artificial",
        "intelligence", "model", "chip", "processor", "keyboard", "screen", "email",
        "browser", "platform", "technology", "tech", "system", "sensor"
    ],
    "emotions": [
        "happy", "sad", "angry", "fear", "afraid", "joy", "love", "hate", "hope",
        "anxiety", "calm", "excited", "bored", "lonely", "proud", "ashamed",
        "grateful", "confused", "surprised", "worried", "peaceful", "nervous",
        "relaxed", "jealous", "guilty", "curious", "delighted", "miserable",
        "frustrated", "optimistic", "pessimistic", "brave", "scared", "kind",
        "cruel", "trust", "doubt", "pain", "pleasure", "comfort"
    ],
}


def plot_2d(points, labels, texts, title, path, annotate_count=10):
    categories = sorted(set(labels))
    plt.figure(figsize=(12, 8))

    for category in categories:
        idx = [i for i, label in enumerate(labels) if label == category]
        plt.scatter(points[idx, 0], points[idx, 1], label=category, alpha=0.75)

    # annotate selected points
    chosen = np.linspace(0, len(texts) - 1, min(annotate_count, len(texts)), dtype=int)
    for i in chosen:
        plt.annotate(
            texts[i],
            (points[i, 0], points[i, 1]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points"
        )

    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def reduce_vectors(vectors, method="tsne"):
    if method == "tsne":
        return TSNE(
            n_components=2,
            perplexity=30,
            learning_rate="auto",
            init="pca",
            random_state=SEED
        ).fit_transform(vectors)

    return PCA(n_components=2, random_state=SEED).fit_transform(vectors)


def make_word_plot():
    print("Loading GloVe vectors...")
    glove = api.load("glove-wiki-gigaword-50")

    words = []
    labels = []
    vectors = []

    for category, category_words in WORD_CATEGORIES.items():
        selected = []
        for word in category_words:
            if word in glove:
                selected.append(word)
            if len(selected) == 40:
                break

        for word in selected:
            words.append(word)
            labels.append(category)
            vectors.append(glove[word])

    vectors = np.array(vectors)
    points = reduce_vectors(vectors, method="tsne")

    plot_2d(
        points,
        labels,
        words,
        "GloVe Word Embedding Space: 200 Words by Semantic Category",
        os.path.join(OUT_DIR, "word_embedding_tsne.png"),
        annotate_count=20
    )

    print(f"Word plot saved with {len(words)} words.")


def get_text_column(df):
    for col in ["text", "content", "article", "description"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find article text column. Columns are: {list(df.columns)}")


def get_category_column(df):
    for col in ["category", "label", "topic"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find category column. Columns are: {list(df.columns)}")


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def make_document_plot():
    df = pd.read_csv("data/bbc_news.csv")

    text_col = get_text_column(df)
    category_col = get_category_column(df)

    categories = ["business", "entertainment", "politics", "sport", "tech"]
    samples = []

    for category in categories:
        part = df[df[category_col].str.lower() == category]
        samples.append(part.sample(n=4, random_state=SEED))

    sample_df = pd.concat(samples).reset_index(drop=True)

    texts = sample_df[text_col].astype(str).tolist()
    labels = sample_df[category_col].astype(str).tolist()

    print("Loading DistilBERT...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    embeddings = []

    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )
            output = model(**encoded)
            embedding = mean_pooling(output, encoded["attention_mask"])
            embeddings.append(embedding.squeeze().numpy())

    embeddings = np.array(embeddings)

    # PCA is used here because only 20 documents are plotted.
    points = reduce_vectors(embeddings, method="pca")

    short_labels = [
        text[:30].replace("\n", " ") + "..."
        for text in texts
    ]

    plot_2d(
        points,
        labels,
        short_labels,
        "BBC News DistilBERT Document Embedding Space: 20 Articles",
        os.path.join(OUT_DIR, "bbc_document_pca.png"),
        annotate_count=20
    )

    print("Document plot saved.")


if __name__ == "__main__":
    make_word_plot()
    make_document_plot()
    print("Done. Plots are in stretch_outputs/")