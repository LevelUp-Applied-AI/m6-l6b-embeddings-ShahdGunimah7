"""
Challenge Extensions for Module 6 Week B — Embeddings Comparison

Run:
    python challenge_extensions.py
"""

import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer, AutoModel

from embeddings_lab import (
    build_tfidf,
    load_glove,
    text_to_glove,
    extract_bert_embedding,
)


def get_top_k(scores, k=5, exclude_index=None):
    indices = np.argsort(scores)[::-1]
    results = []

    for idx in indices:
        if exclude_index is not None and idx == exclude_index:
            continue
        results.append(idx)
        if len(results) == k:
            break

    return results


def safe_normalize(matrix):
    return normalize(matrix, norm="l2", axis=1)


def tier_1_normalization_effect(texts, queries, tfidf_matrix, glove_embeddings,
                                bert_embeddings):
    print("\n" + "=" * 100)
    print("TIER 1 — EMBEDDING NORMALIZATION AND ITS EFFECT")
    print("=" * 100)

    tfidf_dense = tfidf_matrix.toarray()
    glove_matrix = np.array([text_to_glove(text, glove_embeddings) for text in texts])

    representations = {
        "tfidf": tfidf_dense,
        "glove": glove_matrix,
        "bert": bert_embeddings,
    }

    for method, matrix in representations.items():
        normalized_matrix = safe_normalize(matrix)

        print(f"\nMETHOD: {method.upper()}")

        found_difference = False

        for query in queries:
            query_index = texts.index(query)

            cosine_scores = cosine_similarity(
                matrix[query_index].reshape(1, -1),
                matrix
            )[0]

            euclidean_scores = -euclidean_distances(
                normalized_matrix[query_index].reshape(1, -1),
                normalized_matrix
            )[0]

            cosine_top = get_top_k(cosine_scores, k=3, exclude_index=query_index)
            euclidean_top = get_top_k(euclidean_scores, k=3, exclude_index=query_index)

            print("\nQuery:", query[:80], "...")
            print("Cosine top-3:")
            for idx in cosine_top:
                print(" -", texts[idx][:100])

            print("Euclidean on normalized vectors top-3:")
            for idx in euclidean_top:
                print(" -", texts[idx][:100])

            if cosine_top != euclidean_top and not found_difference:
                found_difference = True
                print("\nRanking changed here.")

        if not found_difference:
            print("\nNo ranking change found for this method on these queries.")

    print("\nTier 1 Note:")
    print(
        "Cosine similarity focuses on vector direction, not raw magnitude. "
        "Euclidean distance on L2-normalized vectors is closely related to cosine similarity, "
        "so rankings are often the same or very similar. The distinction matters more when "
        "vectors are not normalized, because magnitude can affect Euclidean distance. It matters "
        "less when all vectors are normalized, since distance mostly reflects direction."
    )


def tier_2_subword_tokenization(texts, tokenizer):
    print("\n" + "=" * 100)
    print("TIER 2 — SUBWORD TOKENIZATION ANALYSIS")
    print("=" * 100)

    ratios = []
    split_counter = Counter()

    for text in texts:
        words = text.split()
        bert_tokens = tokenizer.tokenize(text)

        if len(words) > 0:
            ratios.append(len(bert_tokens) / len(words))

        for word in words:
            clean_word = word.strip().lower()
            pieces = tokenizer.tokenize(clean_word)

            if len(pieces) > 1:
                split_counter[clean_word] += 1

    avg_ratio = sum(ratios) / len(ratios)

    print(f"\nAverage BERT subword tokens per whitespace word: {avg_ratio:.3f}")

    print("\nTop 10 words most frequently split into subwords:")
    for word, count in split_counter.most_common(10):
        print(f"{word}: {count}")

    print("\nTier 2 Analysis:")
    print(
        "GloVe handles unknown words by skipping them, so proper nouns, unusual names, "
        "numbers, punctuation-heavy tokens, and domain-specific terms may disappear from "
        "the average document vector. BERT uses WordPiece tokenization instead, splitting "
        "unfamiliar words into smaller known pieces. This usually preserves more information "
        "than skipping the word completely. For specialized vocabulary, the pieces can sometimes "
        "be meaningful, but they can also be arbitrary fragments. Overall, BERT's strategy is "
        "usually stronger for rare or domain-specific language because it still represents the "
        "word instead of dropping it."
    )


def precision_at_k(ranked_indices, relevant_indices, k):
    top_k = ranked_indices[:k]
    hits = sum(1 for idx in top_k if idx in relevant_indices)
    return hits / k


def reciprocal_rank(ranked_indices, relevant_indices):
    for rank, idx in enumerate(ranked_indices, start=1):
        if idx in relevant_indices:
            return 1 / rank
    return 0.0


def evaluate_retrieval(texts, query_labels, representation_matrix):
    metrics = {
        "mrr": [],
        "p@3": [],
        "p@5": [],
    }

    sim_matrix = cosine_similarity(representation_matrix)

    for query_index, relevant_indices in query_labels.items():
        scores = sim_matrix[query_index]
        ranked = get_top_k(scores, k=len(texts), exclude_index=query_index)

        metrics["mrr"].append(reciprocal_rank(ranked, relevant_indices))
        metrics["p@3"].append(precision_at_k(ranked, relevant_indices, 3))
        metrics["p@5"].append(precision_at_k(ranked, relevant_indices, 5))

    return {
        "MRR": np.mean(metrics["mrr"]),
        "P@3": np.mean(metrics["p@3"]),
        "P@5": np.mean(metrics["p@5"]),
    }


def build_auto_relevance_labels(df, text_column="text", category_column="category"):
    """
    Uses category as a simple relevance label:
    each query's relevant docs are other docs from the same category.

    This is acceptable as a retrieval harness demo.
    For a real project, manually label query-document pairs.
    """
    query_labels = {}

    for category in df[category_column].unique():
        category_indices = df[df[category_column] == category].index.tolist()
        query_index = category_indices[0]

        relevant = set(category_indices[1:11])
        query_labels[query_index] = relevant

    return query_labels


def tier_3_retrieval_evaluation(df, texts, tfidf_matrix, glove_embeddings,
                                bert_embeddings):
    print("\n" + "=" * 100)
    print("TIER 3 — RETRIEVAL EVALUATION HARNESS")
    print("=" * 100)

    query_labels = build_auto_relevance_labels(df)

    tfidf_dense = tfidf_matrix.toarray()
    glove_matrix = np.array([text_to_glove(text, glove_embeddings) for text in texts])

    methods = {
        "TF-IDF": tfidf_dense,
        "GloVe": glove_matrix,
        "DistilBERT": bert_embeddings,
    }

    rows = []

    for method, matrix in methods.items():
        scores = evaluate_retrieval(texts, query_labels, matrix)
        rows.append({
            "method": method,
            "MRR": scores["MRR"],
            "P@3": scores["P@3"],
            "P@5": scores["P@5"],
        })

    results_df = pd.DataFrame(rows)
    print("\nRetrieval metrics:")
    print(results_df.to_string(index=False))

    best_method = results_df.sort_values("MRR", ascending=False).iloc[0]["method"]

    print("\nTier 3 Analysis:")
    print(
        f"Based on this category-based evaluation, the strongest method is {best_method} "
        "by MRR. TF-IDF often performs well when articles share exact keywords. GloVe can "
        "capture some broader word-level meaning, but averaging word vectors loses word order "
        "and context. DistilBERT usually has the strongest semantic representation because it "
        "uses contextual embeddings. On another domain, the ranking might change. For example, "
        "legal documents may reward exact terminology, making TF-IDF competitive, while product "
        "reviews may benefit more from semantic models."
    )

    print("\nHybrid Retrieval Design:")
    print(
        "A practical hybrid system could use TF-IDF first to quickly retrieve the top 50 or "
        "top 100 candidate documents, then use DistilBERT to re-rank only those candidates. "
        "This is faster than running BERT over the entire corpus for every query, while still "
        "getting semantic ranking quality. The tradeoff is that TF-IDF might miss relevant "
        "documents with low keyword overlap, so the BERT re-ranker can only improve candidates "
        "that TF-IDF already retrieved."
    )


if __name__ == "__main__":
    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()

    queries = [
        df[df["category"] == category]["text"].iloc[0]
        for category in df["category"].unique()
    ]

    print(f"Loaded {len(texts)} texts")

    tfidf_matrix, vectorizer = build_tfidf(texts)
    glove_embeddings = load_glove("data/glove_50k_50d.txt")

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    print("Computing BERT embeddings...")
    bert_embeddings = np.array([
        extract_bert_embedding(text, tokenizer, model)
        for text in texts
    ])

    tier_1_normalization_effect(
        texts,
        queries,
        tfidf_matrix,
        glove_embeddings,
        bert_embeddings,
    )

    tier_2_subword_tokenization(texts, tokenizer)

    tier_3_retrieval_evaluation(
        df,
        texts,
        tfidf_matrix,
        glove_embeddings,
        bert_embeddings,
    )