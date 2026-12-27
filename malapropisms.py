"""Score how improbable your writing is, offline.

    python malapropisms.py download        # once, needs the internet
    python malapropisms.py score story.txt # works with the network off

Scores run from 0 to 100. Lower means more improbable. A word's score is its
probability given the text before it. A sentence or paragraph score is the
geometric mean of its word scores.
"""

import argparse
import hashlib
import math
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/ggml-org/Qwen3-0.6B-Base-GGUF/resolve/main/"
    "Qwen3-0.6B-Base-Q8_0.gguf"
)
MODEL_SHA256 = "ebb25a17e79b1f43834410fb711ac3dc985364eb875b45914181f55b9993f2d0"
DEFAULT_MODEL = (
    Path.home() / ".cache" / "improbable-malapropisms" / MODEL_URL.rsplit("/", 1)[1]
)

WORD = re.compile(r"\d+(?:[.,]\d+)+|\w+(?:['’\-]\w+)*")
SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s|$)")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "e.g", "i.e", "vs"}
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")


@dataclass
class Word:
    text: str
    start: int
    logprob: float = 0.0

    @property
    def score(self):
        return 100 * math.exp(self.logprob)


@dataclass
class Passage:
    """A sentence or a paragraph."""

    text: str
    words: list
    sentences: list  # empty for a sentence

    @property
    def score(self):
        return 100 * math.exp(sum(w.logprob for w in self.words) / len(self.words))


def normalise(text):
    """Join hard-wrapped lines, keeping blank lines as paragraph breaks."""
    text = text.replace("\r\n", "\n").strip()
    parts = PARAGRAPH_BREAK.split(text)
    return "\n\n".join(" ".join(p.split("\n")) for p in parts)


def sentence_spans(text):
    """Yield (start, end) for each sentence in one paragraph."""
    start = 0
    for match in SENTENCE_END.finditer(text):
        before = text[start : match.start()].split()
        if (
            match.group() == "."
            and before
            and before[-1].lstrip("\"'“‘(").lower() in ABBREVIATIONS
        ):
            continue
        rest = text[match.end() :].lstrip()
        if rest and rest[0].islower():  # "Why?" she asked.
            continue
        yield start, match.end()
        start = match.end()
    if text[start:].strip():
        yield start, len(text)


def word_logprobs(text, model):
    """Return every word in text with its log probability.

    `model` provides tokenize(bytes) -> ids, piece(id) -> bytes, start_token,
    and logprobs(ids) -> one natural log probability for each of ids[1:].
    """
    words = [Word(m.group(), m.start()) for m in WORD.finditer(text)]
    data = text.encode("utf-8")
    ids = model.tokenize(data)
    pieces = [model.piece(i) for i in ids]
    if b"".join(pieces) != data:
        raise ValueError("The model's tokens do not add back up to the text.")
    logprobs = model.logprobs([model.start_token] + ids)

    spans = []
    for w in words:
        start = len(text[: w.start].encode("utf-8"))
        spans.append((start, start + len(w.text.encode("utf-8"))))

    offset, next_word = 0, 0
    for piece, logprob in zip(pieces, logprobs):
        end = offset + len(piece)
        while next_word < len(spans) and spans[next_word][1] <= offset:
            next_word += 1
        # A token counts towards the first word it touches. Tokens that are only
        # spaces or punctuation count towards none.
        if next_word < len(spans) and spans[next_word][0] < end:
            words[next_word].logprob += logprob
        offset = end
    return words


def score(text, model):
    """Return the paragraphs of text, each with its sentences and words."""
    text = normalise(text)
    words = word_logprobs(text, model)
    paragraphs, offset = [], 0
    for block in text.split("\n\n"):
        sentences = []
        for start, end in sentence_spans(block):
            inside = [w for w in words if offset + start <= w.start < offset + end]
            if inside:
                sentences.append(Passage(block[start:end].strip(), inside, []))
        if sentences:
            inside = [w for s in sentences for w in s.words]
            paragraphs.append(Passage(block, inside, sentences))
        offset += len(block) + 2
    return paragraphs


class LlamaModel:
    """A GGUF model run by llama-cpp-python."""

    BATCH = 64

    def __init__(self, path, n_ctx=4096):
        from llama_cpp import Llama

        self.llama = Llama(
            model_path=str(path), n_ctx=n_ctx, n_batch=self.BATCH, verbose=False
        )
        self.n_ctx = n_ctx
        bos = self.llama.token_bos()
        self.start_token = bos if bos >= 0 else self.llama.token_eos()

    def tokenize(self, data):
        return self.llama.tokenize(data, add_bos=False, special=False)

    def piece(self, token):
        return self.llama.detokenize([token])

    def logprobs(self, ids):
        import numpy as np

        # Llama's own logits_all option keeps every output for every position,
        # which takes gigabytes. Decode in small batches and keep one number per
        # token instead. This uses private attributes, so the version is pinned.
        ctx, batch = self.llama._ctx, self.llama._batch
        n_vocab = self.llama.n_vocab()
        result = []
        ctx.kv_cache_seq_rm(-1, 0, -1)
        position = 0  # tokens held in the model's memory
        for i in range(0, len(ids) - 1, self.BATCH):
            chunk = ids[i : min(i + self.BATCH, len(ids) - 1)]
            if position + len(chunk) > self.n_ctx:
                # Memory is full: start again from the last half window.
                ctx.kv_cache_seq_rm(-1, 0, -1)
                recent = ids[max(0, i - self.n_ctx // 2) : i]
                for j in range(0, len(recent), self.BATCH):
                    part = recent[j : j + self.BATCH]
                    batch.set_batch(part, j, False)
                    ctx.decode(batch)
                position = len(recent)
            batch.set_batch(chunk, position, True)
            ctx.decode(batch)
            for k in range(len(chunk)):
                logits = np.ctypeslib.as_array(ctx.get_logits_ith(k), shape=(n_vocab,))
                logits = logits.astype(np.float64)
                top = logits.max()
                total = top + math.log(np.exp(logits - top).sum())
                result.append(float(logits[ids[i + k + 1]] - total))
            position += len(chunk)
        return result


def format_score(value):
    """Two significant figures, never in scientific notation."""
    if value <= 0:
        return "0"
    decimals = max(0, 1 - math.floor(math.log10(value)))
    return f"{value:.{decimals}f}"


def report(paragraphs):
    lines = []
    for number, paragraph in enumerate(paragraphs, 1):
        lines.append(f"Paragraph {number}: {format_score(paragraph.score)}")
        for sentence in paragraph.sentences:
            lines.append(f"\n  Sentence {format_score(sentence.score)}: {sentence.text}")
            for word in sentence.words:
                lines.append(f"    {format_score(word.score):>10}  {word.text}")
        lines.append("")
    return "\n".join(lines)


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"Downloading the model to {path} ...")
    urllib.request.urlretrieve(MODEL_URL, partial)
    with partial.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        partial.unlink()
        sys.exit("The downloaded file is not the expected model. Nothing was saved.")
    os.replace(partial, path)
    print("Done. Scoring now works offline.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the model (once)")
    scoring = commands.add_parser("score", help="score a text file")
    scoring.add_argument("file", type=Path)
    args = parser.parse_args(argv)

    if args.command == "download":
        download(args.model)
        return
    if not args.model.is_file():
        sys.exit(f"No model at {args.model}. Run: python malapropisms.py download")
    paragraphs = score(args.file.read_text(encoding="utf-8-sig"), LlamaModel(args.model))
    print(report(paragraphs) if paragraphs else "No words to score.")


if __name__ == "__main__":
    main()
