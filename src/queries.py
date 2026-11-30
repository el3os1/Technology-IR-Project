from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

PositionalIndex = Mapping[str, Mapping[str, Iterable[int]]]

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DEFAULT_INDEX_PATH = SRC_DIR / "output" / "positional_index.json"
RESULTS_DIR = PROJECT_DIR / "results"

REQUIRED_QUERIES = [
    "machine",
    "machine learning",
    "data science",
    "machine learning AND data science",
    "machine learning AND NOT data science",
]

_AND_NOT = re.compile(r"\s+AND\s+NOT\s+")
_AND = re.compile(r"\s+AND\s+")


def _document_sort_key(document_id: str) -> int:
    suffix = document_id.lower().removeprefix("d")
    try:
        return int(suffix)
    except ValueError:
        return 10**9


def _normalize_phrase(phrase: str) -> List[str]:
    if not isinstance(phrase, str):
        raise TypeError("phrase must be a string")
    terms = phrase.lower().split()
    if not terms:
        raise ValueError("phrase cannot be empty")
    return terms


def term_query(index: PositionalIndex, term: str) -> Dict[str, List[int]]:
    terms = _normalize_phrase(term)
    if len(terms) != 1:
        raise ValueError("term_query expects a single term without spaces")

    target = terms[0]
    if target not in index:
        return {}

    matches: Dict[str, List[int]] = {}
    for document_id in sorted(index[target].keys(), key=_document_sort_key):
        positions = sorted(set(index[target][document_id]))
        if positions:
            matches[document_id] = positions

    return matches


def phrase_query(index: PositionalIndex, phrase: str) -> Dict[str, List[int]]:
    terms = _normalize_phrase(phrase)

    if any(term not in index for term in terms):
        return {}

    candidate_docs: Set[str] = set(index[terms[0]].keys())
    for term in terms[1:]:
        candidate_docs.intersection_update(index[term].keys())

    matches: Dict[str, List[int]] = {}
    for document_id in sorted(candidate_docs, key=_document_sort_key):
        term_positions = [
            set(index[term][document_id]) for term in terms
        ]

        starting_positions = sorted(
            position
            for position in term_positions[0]
            if all(
                position + offset in term_positions[offset]
                for offset in range(1, len(terms))
            )
        )

        if starting_positions:
            matches[document_id] = starting_positions

    return matches


def boolean_and(index: PositionalIndex, phrase1: str, phrase2: str) -> List[str]:
    docs1 = set(phrase_query(index, phrase1))
    docs2 = set(phrase_query(index, phrase2))
    return sorted(docs1 & docs2, key=_document_sort_key)


def boolean_and_not(index: PositionalIndex, phrase1: str, phrase2: str) -> List[str]:
    docs1 = set(phrase_query(index, phrase1))
    docs2 = set(phrase_query(index, phrase2))
    return sorted(docs1 - docs2, key=_document_sort_key)


def load_positional_index(index_path: str | Path | None = None) -> dict:
    if index_path is None:
        candidates = [
            DEFAULT_INDEX_PATH,
            RESULTS_DIR / "positional_index.json",
            SRC_DIR / "positional_index.json",
        ]
        for candidate in candidates:
            if candidate.is_file():
                index_path = candidate
                break
        else:
            raise FileNotFoundError(
                f"Positional index not found: {DEFAULT_INDEX_PATH}\n"
                "Run src/positional_index.py first to generate it."
            )
    else:
        index_path = Path(index_path)
        if not index_path.is_file():
            raise FileNotFoundError(f"Positional index not found: {index_path}")

    with index_path.open("r", encoding="utf-8") as file:
        index = json.load(file)

    if not isinstance(index, dict):
        raise ValueError("Invalid positional index: expected a JSON object")
    return index


def phrase_ranges(phrase: str, starting_positions: Iterable[int]) -> str:
    length = len(_normalize_phrase(phrase))
    return ", ".join(f"{p}-{p + length - 1}" for p in starting_positions)


def parse_query(text: str) -> Dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("query must be a string")
    text = " ".join(text.split())
    if not text:
        raise ValueError("query cannot be empty")

    if _AND_NOT.search(text):
        query_type, parts = "AND NOT", _AND_NOT.split(text)
    elif _AND.search(text):
        query_type, parts = "AND", _AND.split(text)
    else:
        parts = [text]
        query_type = "TERM" if len(text.split()) == 1 else "PHRASE"

    expected_parts = 1 if query_type in ("TERM", "PHRASE") else 2
    if len(parts) != expected_parts:
        raise ValueError(
            "Only one operator is supported: 'phrase AND phrase' or 'phrase AND NOT phrase'"
        )
    for part in parts:
        if any(token in ("AND", "NOT") for token in part.split()):
            raise ValueError(
                f"Invalid query: {text!r}. Use 'term', 'phrase', 'phrase AND phrase', "
                "or 'phrase AND NOT phrase' (operators in upper case)."
            )

    phrases = [part.lower() for part in parts]

    if query_type == "AND":
        terms = phrases[0].split() + phrases[1].split()
    else:
        terms = phrases[0].split()

    return {"query": text, "type": query_type, "phrases": phrases, "query_terms": terms}


def run_query(index: PositionalIndex, text: str) -> Dict[str, Any]:
    parsed = parse_query(text)
    query_type = parsed["type"]
    phrases = parsed["phrases"]

    if query_type == "TERM":
        documents = list(term_query(index, phrases[0]))
        shown_phrases = phrases
    elif query_type == "PHRASE":
        documents = list(phrase_query(index, phrases[0]))
        shown_phrases = phrases
    elif query_type == "AND":
        documents = boolean_and(index, phrases[0], phrases[1])
        shown_phrases = phrases
    else:
        documents = boolean_and_not(index, phrases[0], phrases[1])
        shown_phrases = phrases[:1]

    positions_by_phrase = {
        p: (term_query(index, p) if len(p.split()) == 1 else phrase_query(index, p))
        for p in shown_phrases
    }
    matches: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for document_id in documents:
        matches[document_id] = {
            phrase: {
                "starting_positions": positions_by_phrase[phrase][document_id],
                "token_ranges": phrase_ranges(
                    phrase, positions_by_phrase[phrase][document_id]
                ),
            }
            for phrase in shown_phrases
        }

    return {
        "query": parsed["query"],
        "type": query_type,
        "phrases": phrases,
        "documents": documents,
        "matches": matches,
        "query_terms": parsed["query_terms"],
        "query_term_counts": dict(Counter(parsed["query_terms"])),
    }


def format_result(result: Mapping[str, Any]) -> str:
    lines = [f'{result["type"]} QUERY: "{result["query"]}"']

    if not result["documents"]:
        lines.append("  No matching documents.")
    else:
        if result["type"] == "TERM":
            lines.append(f'  {"Matched document":<18}Positions')
            for doc in result["documents"]:
                info = result["matches"][doc][result["phrases"][0]]
                positions = ", ".join(map(str, info["starting_positions"]))
                lines.append(f"  {doc:<18}{positions}")
        elif result["type"] == "PHRASE":
            lines.append(f'  {"Matched document":<18}{"Starting positions":<22}Phrase token ranges')
            for doc in result["documents"]:
                info = result["matches"][doc][result["phrases"][0]]
                starts = ", ".join(map(str, info["starting_positions"]))
                lines.append(f"  {doc:<18}{starts:<22}{info['token_ranges']}")
        else:
            for doc in result["documents"]:
                parts = [
                    f'"{phrase}" at {info["starting_positions"]} ({info["token_ranges"]})'
                    for phrase, info in result["matches"][doc].items()
                ]
                lines.append(f"  {doc}: " + "; ".join(parts))

    lines.append("  Matching documents: " + (", ".join(result["documents"]) or "none"))
    lines.append("  Query terms (for similarity): " + ", ".join(result["query_terms"]))
    return "\n".join(lines)


def save_results(results: List[Mapping[str, Any]], output_dir: str | Path | None = None) -> Path:
    output_dir = Path(output_dir) if output_dir is not None else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    text_file = output_dir / "queries_results.txt"
    json_file = output_dir / "queries_results.json"
    text_file.write_text("\n\n".join(format_result(r) for r in results) + "\n", encoding="utf-8")
    json_file.write_text(json.dumps(list(results), indent=2), encoding="utf-8")
    return output_dir


def _interactive(index: PositionalIndex) -> List[Dict[str, Any]]:
    print('Type a query (e.g. machine, machine learning, or machine learning AND NOT data science). Empty line to finish.')
    results = []
    while True:
        try:
            text = input("query> ").strip()
        except EOFError:
            break
        if not text:
            break
        try:
            result = run_query(index, text)
        except ValueError as error:
            print(f"  {error}")
            continue
        print(format_result(result) + "\n")
        results.append(result)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Term, Phrase, and Boolean queries over the positional index.")
    parser.add_argument("query", nargs="*", help='query text, e.g. "machine learning AND data science"')
    parser.add_argument("--interactive", action="store_true", help="type queries one by one")
    parser.add_argument("--index", help="path to positional_index.json")
    parser.add_argument("--no-save", action="store_true", help="do not write the results/ files")
    args = parser.parse_args(argv)

    try:
        index = load_positional_index(args.index)
        if args.interactive:
            results = _interactive(index)
        else:
            queries = [" ".join(args.query)] if args.query else REQUIRED_QUERIES
            results = [run_query(index, q) for q in queries]
            print("\n\n".join(format_result(r) for r in results))
    except (FileNotFoundError, ValueError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if results and not args.no_save:
        print(f"\nSaved to: {save_results(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
