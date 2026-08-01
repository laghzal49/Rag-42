from collections import Counter
import math
documents = [
    "the cat sat on the mat",
    "the cat sat on the cat mat",
    "the dog ran in the park",
    "the bird flew over the house",
    "the fish swam in the pond",
    "the rabbit hopped through the field",
    "the horse trotted down the road",
]

query = "cat mat"
doc_tokens = [doc.lower().split() for doc in documents]
query_tokens = query.lower().split()

N = len(documents)
doc_len = [len(tokens) for tokens in doc_tokens]
avgdl = sum(doc_len) / N


doc_freq: Counter = Counter()
for tokens in doc_tokens:
    for term in set(tokens):
        doc_freq[term] += 1

print(f"Number of documents {N}")
print(f"Documents len {doc_len}")
print(f"average doucemnt len (avdgl) {avgdl}")

print(doc_freq["cat"])


def coumpute_idf(term, N, doc_freq):
    n = doc_freq.get(term, 0)
    return math.log((N - n + 0.5) / (n + 0.5))


def bm25_score(doc_tokens, query_tokens, doc_freq, N, avgdl, k1=1.2, b=0.75):
    doc_len = len(doc_tokens)
    term_freq = Counter(doc_tokens)
    score = 0
    score_berakdown = []
    for term in query_tokens:
        if term not in term_freq:
            continue
        tf = term_freq[term]
        idf = coumpute_idf(term, N, doc_freq)
        numertor = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / avgdl))
        term_socre = idf * (numertor / denominator)
        score += term_socre
        score_berakdown.append({"term": term, "tf": tf, "idf": idf, "term_score": term_socre})
    return score, score_berakdown


results = []
for i, tokens in enumerate(doc_tokens):
    score, breakdown = bm25_score(tokens, query_tokens, doc_freq, N, avgdl)
    results.append(
        {
            "doc_id": i + 1,
            "score": score,
            "breakdown": breakdown,
            "length": len(tokens),
        }
    )
print(results)
