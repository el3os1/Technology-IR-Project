"""Build the Spark-based positional index."""
"""
Information Storage and Retrieval - Project (Technology version)
Member 2: Positional Index using Apache Spark (PySpark)

What this program does
----------------------
1. Reads d1.txt ... d10.txt from the ./data folder using Spark.
2. Tokenizes every document (lowercase + split on whitespace).
3. Gives every token a 1-based position inside its document.
4. Builds the positional index:   term -> { document : [positions] }
5. Prints the index and saves it to:
      output/positional_index.txt   (human-readable, same format as the PDF)
      output/positional_index.json  (machine-readable, for teammates' code)

Run:  python positional_index.py
"""

import json
import os
import shutil
import sys
from pathlib import Path

from pyspark.sql import SparkSession

# ----------------------------------------------------------------------------
# Paths (always relative to this file, so it works from any terminal folder)
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_TXT = OUTPUT_DIR / "positional_index.txt"
OUTPUT_JSON = OUTPUT_DIR / "positional_index.json"

EXPECTED_DOCUMENT_COUNT = 10


# ----------------------------------------------------------------------------
# Small helper functions (these run on the Spark workers, so keep them simple)
# ----------------------------------------------------------------------------
def get_document_id(file_path):
    """'file:/C:/.../data/d5.txt'  ->  'd5'"""
    file_name = file_path.replace("\\", "/").split("/")[-1]   # 'd5.txt'
    return file_name.rsplit(".", 1)[0].lower()                # 'd5'


def tokenize_document(path_and_text):
    """
    Input : (file_path, full_text_of_file)
    Output: a LIST of (term, (document_id, position)) records, one per token.

    Tokenization = lowercase, then split on whitespace (as the PDF specifies).
    Positions start at 1 and count EVERY token, including repeated words.
    """
    file_path, text = path_and_text
    document_id = get_document_id(file_path)
    tokens = text.lower().split()
    return [(token, (document_id, position))
            for position, token in enumerate(tokens, start=1)]


def group_positions_by_document(postings):
    """
    Input : all (document_id, position) pairs of ONE term, in any order
    Output: [(document_id, [sorted positions]), ...] sorted by document number
    """
    positions_per_document = {}
    for document_id, position in postings:
        positions_per_document.setdefault(document_id, []).append(position)

    # d1, d2, ..., d10 must be sorted by NUMBER (otherwise 'd10' < 'd2')
    sorted_documents = sorted(positions_per_document.items(),
                              key=lambda item: int(item[0][1:]))
    return [(document_id, sorted(set(positions)))
            for document_id, positions in sorted_documents]


# ----------------------------------------------------------------------------
# Input checks with helpful error messages
# ----------------------------------------------------------------------------
def check_java():
    if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        sys.exit("ERROR: Java was not found. Spark needs a JDK (17 recommended).\n"
                 "       Install it, reopen the terminal, and check with: java -version\n"
                 "       See README.md -> Troubleshooting.")


def check_dataset():
    if not DATA_DIR.is_dir():
        sys.exit(f"ERROR: data folder not found: {DATA_DIR}\n"
                 "       Create it and put d1.txt ... d10.txt inside.")
    files = sorted(DATA_DIR.glob("d*.txt"))
    if not files:
        sys.exit(f"ERROR: no d*.txt files found in {DATA_DIR}")
    empty = [f.name for f in files if not f.read_text(encoding="utf-8").strip()]
    if empty:
        sys.exit(f"ERROR: these files are empty: {', '.join(empty)}")
    if len(files) != EXPECTED_DOCUMENT_COUNT:
        print(f"WARNING: expected {EXPECTED_DOCUMENT_COUNT} documents but found "
              f"{len(files)} in {DATA_DIR}")


# ----------------------------------------------------------------------------
# Main Spark pipeline
# ----------------------------------------------------------------------------
def build_positional_index(spark):
    sc = spark.sparkContext

    # STEP 1 - read all files. Result RDD: (file_path, whole_file_text)
    # as_uri() gives 'file:///C:/...' which also works on Windows.
    data_pattern = DATA_DIR.as_uri() + "/d*.txt"
    documents_rdd = sc.wholeTextFiles(data_pattern)

    # STEP 2+3+4 - tokenize, number the tokens, emit (term, (doc, position))
    records_rdd = documents_rdd.flatMap(tokenize_document)

    # STEP 5 - bring all records of the same term together
    grouped_rdd = records_rdd.groupByKey()

    # STEP 6 - for each term: organise positions by document
    index_rdd = grouped_rdd.mapValues(group_positions_by_document)

    # STEP 7 - sort terms alphabetically
    sorted_index_rdd = index_rdd.sortByKey()

    # STEP 8 - bring the (small) result back to the driver
    return sorted_index_rdd.collect(), documents_rdd.count()


def format_index_line(term, postings):
    """('machine', [('d1',[1]), ('d5',[1,3,9])]) -> 'machine d1: 1; d5: 1, 3, 9'"""
    parts = [f"{doc}: {', '.join(str(p) for p in positions)}"
             for doc, positions in postings]
    return f"{term} " + "; ".join(parts)


def save_results(index):
    OUTPUT_DIR.mkdir(exist_ok=True)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        for term, postings in index:
            f.write(format_index_line(term, postings) + "\n")

    # JSON version: {"machine": {"d1": [1], "d5": [1, 3, 9]}, ...}
    as_dict = {term: {doc: positions for doc, positions in postings}
               for term, postings in index}
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(as_dict, f, indent=2)


def main():
    check_java()
    check_dataset()

    # Make Spark's Python workers use the same Python as this script
    # (avoids the "Python worker failed to connect" error on Windows).
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (SparkSession.builder
             .appName("PositionalIndex_Technology")
             .master("local[*]")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    try:
        index, document_count = build_positional_index(spark)
    finally:
        spark.stop()          # always release Spark, even if something failed

    save_results(index)

    print(f"\nDocuments read : {document_count}")
    print(f"Unique terms   : {len(index)}\n")
    print("POSITIONAL INDEX (term  document: positions)")
    print("-" * 60)
    for term, postings in index:
        print(format_index_line(term, postings))
    print("-" * 60)
    print(f"Saved to: {OUTPUT_TXT}")
    print(f"Saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
