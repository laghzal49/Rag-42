import math


N = 1000  # number of documents

# ngolo lword kana f 900 file
n_commun = 900

idf_common = math.log((N - n_commun + 0.5) / (n_commun + 0.5) + 1.0)
# ngolo daba lword gha f2 file
n_rare = 2

idf_rare = math.log((N - n_rare + 0.5) / (n_rare + 0.5) + 1.0)
print(f"Common Word IDF: {idf_common:.4f}")  # ~ 0.10
print(f"Rare Word IDF:   {idf_rare:.4f}")  # ~ 5.99

k1 = 1.5

for tf in [1, 2, 3, 5, 10, 50]:
    saturated_score = tf / (tf + k1)
    print(f"TF = {tf:2d}  --> Saturated Score = {saturated_score:.4f}")

k1 = 1.5
b = 0.75
avgdl = 100  # Average document length is 100 words

# Doc A: Short chunk (20 words)
doc_len_short = 20
K_short = k1 * (1 - b + b * (doc_len_short / avgdl))


doc_len_long = 1000
K_long = k1 * (1 - b + b * (doc_len_long / avgdl))

score_short = 2 / (2 + K_short)
score_long = 2 / (2 + K_long)
print(f"Short Doc Score (20 words):   {score_short:.4f}")
print(f"Long Doc Score (1000 words):  {score_long:.4f}")
