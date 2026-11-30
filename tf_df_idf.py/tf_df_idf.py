
import json
import math

INDEX_FILE = "output/positional_index.json"  


def get_documents(index):
    """All document ids found in the index, sorted by number (d1, d2, ..., d10)."""
    docs = {d for postings in index.values() for d in postings}
    return sorted(docs, key=lambda d: int(d[1:]))


def compute_tf(index, DOCS):
    """TF(term, doc) = number of positions of the term in that doc (0 if absent)."""
    return {term: {d: len(postings.get(d, [])) for d in DOCS}
            for term, postings in index.items()}


def compute_df(index):
    """DF(term) = number of documents that contain the term."""
    return {term: len(postings) for term, postings in index.items()}


def compute_idf(df, N):
    """IDF(term) = log10(N / DF)."""
    return {term: math.log10(N / d) for term, d in df.items()}


def main():
    with open(INDEX_FILE, encoding="utf-8") as f:
        index = json.load(f)
    terms = sorted(index)

    DOCS = get_documents(index)
    N = len(DOCS)                     
    print("Number of documents N =", N, "\n")

    tf = compute_tf(index, DOCS)
    df = compute_df(index)
    idf = compute_idf(df, N)

    print("TERM FREQUENCY (TF)")
    print(f"{'term':<14}" + "".join(f"{d:>5}" for d in DOCS))
    for t in terms:
        print(f"{t:<14}" + "".join(f"{tf[t][d]:>5}" for d in DOCS))

    print("\nDF and IDF  (IDF = log10(N/DF), N = %d)" % N)
    print(f"{'term':<14}{'DF':>4}{'IDF':>10}")
    for t in terms:
        print(f"{t:<14}{df[t]:>4}{idf[t]:>10.4f}")

    with open("output/tf_df_idf.json", "w", encoding="utf-8") as f:
        json.dump({"tf": tf, "df": df, "idf": idf}, f, indent=2)


if __name__ == "__main__":
    main()
