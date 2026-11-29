"""Load and tokenize the Technology document collection."""
"""
Member 1 - Dataset Processing (Technology version)
1) Creates d1.txt ... d10.txt in ./dataset
2) Reads them back and tokenizes: lowercase + split on whitespace
3) Writes tokens.json (doc -> list of tokens) and tokens.txt (doc, position, token)
Positions are 1-based and count every token left to right.
"""
import os, json

DOCS = {
    "d1":  "machine learning",
    "d2":  "machine learning improves data processing",
    "d3":  "data science tools support analysis",
    "d4":  "artificial intelligence powers smart systems",
    "d5":  "machine learning machine models support data science and machine learning",
    "d6":  "cloud computing supports data storage",
    "d7":  "artificial intelligence uses machine learning models",
    "d8":  "data science explores data analytics through research computing systems",
    "d9":  "cloud computing cloud storage supports data systems",
    "d10": "machine learning models improve machine learning applications research data systems",
}
OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(OUT, "dataset")

def create_files():
    os.makedirs(DATA, exist_ok=True)
    for d, text in DOCS.items():
        with open(os.path.join(DATA, d + ".txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")

def tokenize(text):
    return text.lower().split()          # whitespace tokenization

def load_tokens():
    tokens = {}
    for i in range(1, 11):
        name = f"d{i}"
        with open(os.path.join(DATA, name + ".txt"), encoding="utf-8") as f:
            tokens[name] = tokenize(f.read())
    return tokens

if __name__ == "__main__":
    create_files()
    tokens = load_tokens()
    with open(os.path.join(OUT, "tokens.json"), "w") as f:
        json.dump(tokens, f, indent=2)
    with open(os.path.join(OUT, "tokens.txt"), "w") as f:
        for d, toks in tokens.items():
            for pos, t in enumerate(toks, start=1):
                f.write(f"{d}\t{pos}\t{t}\n")
    for d, toks in tokens.items():
        print(d, len(toks), toks)
