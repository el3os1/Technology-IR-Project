"""
Validates output/positional_index.txt against the Technology
"Positional Index (expected)" table copied from the official PDF (page 11).

Run AFTER positional_index.py:   python validate_index.py
"""
import sys
from pathlib import Path

GENERATED_FILE = Path(__file__).resolve().parent / "output" / "positional_index.txt"

# Copied exactly from the PDF (Technology version, Part 2)
EXPECTED_FROM_PDF = """
analysis d3: 5
analytics d8: 5
and d5: 8
applications d10: 7
artificial d4: 1; d7: 1
cloud d6: 1; d9: 1, 3
computing d6: 2; d8: 8; d9: 2
data d2: 4; d3: 1; d5: 6; d6: 4; d8: 1, 4; d9: 6; d10: 9
explores d8: 3
improve d10: 4
improves d2: 3
intelligence d4: 2; d7: 2
learning d1: 2; d2: 2; d5: 2, 10; d7: 5; d10: 2, 6
machine d1: 1; d2: 1; d5: 1, 3, 9; d7: 4; d10: 1, 5
models d5: 4; d7: 6; d10: 3
powers d4: 3
processing d2: 5
research d8: 7; d10: 8
science d3: 2; d5: 7; d8: 2
smart d4: 4
storage d6: 5; d9: 4
support d3: 4; d5: 5
supports d6: 3; d9: 5
systems d4: 5; d8: 9; d9: 7; d10: 10
through d8: 6
tools d3: 3
uses d7: 3
"""


def parse(text):
    """'machine d1: 1; d5: 1, 3, 9' -> {'machine': {'d1': [1], 'd5': [1, 3, 9]}}"""
    index = {}
    for line in text.strip().splitlines():
        term, rest = line.strip().split(" ", 1)
        postings = {}
        for chunk in rest.split(";"):
            doc, positions = chunk.strip().split(":")
            postings[doc.strip()] = [int(p) for p in positions.split(",")]
        index[term] = postings
    return index


def main():
    if not GENERATED_FILE.exists():
        sys.exit(f"ERROR: {GENERATED_FILE} not found. Run positional_index.py first.")

    expected = parse(EXPECTED_FROM_PDF)
    generated = parse(GENERATED_FILE.read_text(encoding="utf-8"))
    problems = 0

    for term in sorted(set(expected) | set(generated)):
        if term not in generated:
            print(f"MISSING TERM   : {term}\n   expected: {expected[term]}")
            problems += 1
        elif term not in expected:
            print(f"EXTRA TERM     : {term}\n   generated: {generated[term]}")
            problems += 1
        elif expected[term] != generated[term]:
            print(f"DIFFERENT TERM : {term}\n   expected : {expected[term]}"
                  f"\n   generated: {generated[term]}")
            problems += 1

    # Alphabetical order check of the file itself
    file_terms = [l.split(" ", 1)[0] for l in
                  GENERATED_FILE.read_text(encoding="utf-8").strip().splitlines()]
    if file_terms != sorted(file_terms):
        print("ORDER PROBLEM  : terms in the file are not alphabetical")
        problems += 1

    print(f"Terms expected: {len(expected)} | generated: {len(generated)}")
    if problems == 0:
        print("VALIDATION PASSED: generated index is identical to the PDF.")
    else:
        print(f"VALIDATION FAILED: {problems} problem(s) found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
