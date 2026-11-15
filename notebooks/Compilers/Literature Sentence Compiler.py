"""Build a reproducible 2,000-passage dataset from Project Gutenberg books."""

import argparse
import csv
import random
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "literary_sentences_2000.csv"
SAMPLES_PER_BOOK = 200
OUTPUT_COLUMNS = ["statement_id", "text", "length", "title", "genre"]
BOOKS = (
    {"id": 829, "title": "Gulliver's Travels", "genre": "Novel"},
    {"id": 74, "title": "The Adventures of Tom Sawyer", "genre": "Novel"},
    {"id": 46, "title": "A Christmas Carol", "genre": "Novella"},
    {"id": 5230, "title": "The Invisible Man", "genre": "Novel"},
    {"id": 84, "title": "Frankenstein", "genre": "Novel"},
    {"id": 940, "title": "The Last of the Mohicans", "genre": "Novel"},
    {"id": 2852, "title": "The Hound of the Baskervilles", "genre": "Novel"},
    {"id": 1342, "title": "Pride and Prejudice", "genre": "Novel"},
    {"id": 1524, "title": "Hamlet", "genre": "Play"},
    {"id": 18, "title": "The Federalist Papers", "genre": "Political essays"},
)
WORD_PATTERN = re.compile(r"\b[\w]+(?:['’][\w]+)*\b", flags=re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'“‘(\[]*[A-Z0-9])")
START_MARKER = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b",
    flags=re.IGNORECASE,
)
END_MARKER = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK\b",
    flags=re.IGNORECASE,
)


def fetch_book_text(book_id):
    """Download a Gutenberg plain-text ebook."""
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    request = Request(
        url,
        headers={"User-Agent": "EORE-ML-Game educational dataset builder"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8-sig")
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(
            f"Could not download Project Gutenberg ebook {book_id} from {url}: "
            f"{error}"
        ) from error


def extract_book_body(text):
    """Remove Project Gutenberg's license/header and footer from an ebook."""
    lines = text.splitlines()
    start_index = next(
        (index for index, line in enumerate(lines) if START_MARKER.search(line)),
        None,
    )
    if start_index is None:
        raise ValueError("Project Gutenberg start marker was not found in the text.")

    end_index = next(
        (
            index
            for index in range(start_index + 1, len(lines))
            if END_MARKER.search(lines[index])
        ),
        None,
    )
    if end_index is None:
        raise ValueError("Project Gutenberg end marker was not found in the text.")
    return "\n".join(lines[start_index + 1 : end_index])


def count_words(text):
    """Count word tokens, keeping contractions as one word."""
    return len(WORD_PATTERN.findall(text))


def _sentences_in_paragraph(paragraph):
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    if not paragraph or re.fullmatch(r"[\W\d_]+", paragraph):
        return []

    if re.fullmatch(
        r"(?i)(?:chapter|book|act|scene|prologue|epilogue)\b.*",
        paragraph,
    ):
        return []

    return [
        sentence.strip()
        for sentence in SENTENCE_BOUNDARY.split(paragraph)
        if sentence.strip()
    ]


def eligible_passages(text, min_words=10):
    """Return unique one- or two-sentence passages meeting the word minimum."""
    if min_words < 1:
        raise ValueError("min_words must be at least 1.")

    body = extract_book_body(text)
    passages = []
    seen = set()
    for paragraph in re.split(r"\n\s*\n", body):
        sentences = _sentences_in_paragraph(paragraph)
        for start in range(len(sentences)):
            for count in (1, 2):
                if start + count > len(sentences):
                    continue
                passage = " ".join(sentences[start : start + count])
                passage = re.sub(r"\s+", " ", passage).strip()
                if count_words(passage) < min_words or passage in seen:
                    continue
                seen.add(passage)
                passages.append(passage)
    return passages


def build_dataset(seed=42, samples_per_book=SAMPLES_PER_BOOK):
    """Download each book and randomly select the requested number of passages."""
    if samples_per_book < 1:
        raise ValueError("samples_per_book must be at least 1.")

    rng = random.Random(seed)
    rows = []
    for book in BOOKS:
        passages = eligible_passages(fetch_book_text(book["id"]), min_words=10)
        if len(passages) < samples_per_book:
            raise ValueError(
                f"{book['title']} has only {len(passages)} eligible unique passages; "
                f"{samples_per_book} are required."
            )

        for passage in rng.sample(passages, samples_per_book):
            rows.append(
                {
                    "statement_id": f"LIT-{len(rows) + 1:04d}",
                    "text": passage,
                    "length": count_words(passage),
                    "title": book["title"],
                    "genre": book["genre"],
                }
            )
    return rows


def write_dataset(rows, output_path=DEFAULT_OUTPUT):
    """Write rows using the requested CSV columns."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--samples-per-book",
        type=int,
        default=SAMPLES_PER_BOOK,
        help="Number of passages to sample from each book (default: 200)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV destination (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)
    rows = build_dataset(seed=args.seed, samples_per_book=args.samples_per_book)
    output_path = write_dataset(rows, args.output)
    print(f"Saved {len(rows)} passages to {output_path}.")
    return 0


if __name__ == "__main__":
    main()