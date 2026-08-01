import math
from chunking import Chunk
from transformers import AutoTokenizer


class bm25:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "bert-base-uncased",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks: list[Chunk] = chunks
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.k1 = k1
        self.b = b
        self.corpus_tokens = self.tokenzie_chunks()
        self.N = len(self.corpus_tokens)
        total = sum(len(doc) for doc in self.corpus_tokens)
        self.avgd = total / self.N if self.N > 0 else 0.0
        self.idf = self._calculate_idf()

    def tokenzie_chunks(self) -> list[list[str]]:
        tokenzied_corups = []
        for chunk in self.chunks:
            tokens = self.tokenizer.tokenize(chunk.text)
            tokenzied_corups.append(tokens)
        return tokenzied_corups

    def _calculate_idf(self) -> dict[str, float]:
        doc_counts: dict[str, int] = {}
        for doc in self.corpus_tokens:
            for word in set(doc):
                doc_counts[word] = doc_counts.get(word, 0) + 1
        idf = {}
        for word, n_q in doc_counts.items():
            idf[word] = math.log(
                (self.N - n_q + 0.5) / (n_q + 0.5) + 1.0
            )
        return idf

    def score(self, query: str, index: int) -> float:
        query_token = self.tokenizer.tokenize(query)
        doc_token = self.corpus_tokens[index]
        doc_len = len(doc_token)
        if doc_len == 0 or self.avgd == 0:
            return 0.0

        doc_tf: dict[str, int] = {}
        for word in doc_token:
            doc_tf[word] = doc_tf.get(word, 0) + 1

        total_score = 0.0
        for t in query_token:
            if t in doc_tf:
                tf = doc_tf[t]
                idf_val = self.idf.get(t, 0.0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * (doc_len / self.avgd)
                )
                total_score += idf_val * (numerator / denominator)

        return total_score

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        scores = [self.score(query, i) for i in range(self.N)]
        sorted_indices = sorted(range(len(scores)),
                                key=lambda i: scores[i], reverse=True)
        top_indicees = sorted_indices[:top_k]
        return [self.chunks[i] for i in top_indicees]
