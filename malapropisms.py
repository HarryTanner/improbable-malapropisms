"""Score how improbable your writing is, offline.

    python malapropisms.py write           # scores appear as you type
    python malapropisms.py write story.txt # the same, opening or naming a file
    python malapropisms.py score story.txt # print every score in a file

The first run downloads the model, which needs the internet. After that
everything works offline. "python malapropisms.py download" fetches it early.

Scores run from 0 to 100. Lower means more improbable. A word's score is its
probability given the text before it. A sentence or paragraph score is the
geometric mean of its word scores.
"""

import argparse
import bisect
import datetime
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
UNFINISHED_WORD = re.compile(r"(?:\w+['’\-])*\w+['’\-]?\Z")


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

    spans, chars, position = [], 0, 0
    for w in words:
        position += len(text[chars : w.start].encode("utf-8"))
        chars = w.start
        spans.append((position, position + len(w.text.encode("utf-8"))))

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
    starts = [w.start for w in words]

    def between(start, end):
        return words[bisect.bisect_left(starts, start) : bisect.bisect_left(starts, end)]

    paragraphs, offset = [], 0
    for block in text.split("\n\n"):
        sentences = []
        for start, end in sentence_spans(block):
            inside = between(offset + start, offset + end)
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
        self._pieces = {}
        self._forget()

    def _forget(self):
        self._ids = []  # the last text scored
        self._results = []  # and its log probabilities
        # The model's memory holds _ids[_first : _first + _held].
        self._first = self._held = 0

    def tokenize(self, data):
        return self.llama.tokenize(data, add_bos=False, special=False)

    def piece(self, token):
        if token not in self._pieces:
            self._pieces[token] = self.llama.detokenize([token])
        return self._pieces[token]

    def logprobs(self, ids):
        """Return a log probability for each of ids[1:].

        Work done for the unchanged start of the previous call is reused.
        """
        same = 0
        for old, new in zip(self._ids, ids):
            if old != new:
                break
            same += 1
        keep = max(0, min(same, len(ids)) - 1)
        results = self._results[:keep]
        try:
            self._extend(ids, results)
        except BaseException:
            self._forget()
            raise
        self._ids, self._results = list(ids), results
        return list(results)

    def _extend(self, ids, results):
        """Append the missing log probabilities to results."""
        import numpy as np

        # Llama's own logits_all option keeps every output for every position,
        # which takes gigabytes. Decode in small batches and keep one number per
        # token instead. This uses private attributes, so the version is pinned.
        ctx, batch = self.llama._ctx, self.llama._batch
        n_vocab = self.llama.n_vocab()
        start = len(results)
        if start == len(ids) - 1:
            return
        if self._first <= start <= self._first + self._held:
            self._held = start - self._first
            ctx.kv_cache_seq_rm(-1, self._held, -1)
        else:
            self._refill(ids, start)
        for i in range(start, len(ids) - 1, self.BATCH):
            chunk = ids[i : min(i + self.BATCH, len(ids) - 1)]
            if self._held + len(chunk) > self.n_ctx:
                self._refill(ids, i)
            batch.set_batch(chunk, self._held, True)
            ctx.decode(batch)
            self._held += len(chunk)
            for k in range(len(chunk)):
                logits = np.ctypeslib.as_array(ctx.get_logits_ith(k), shape=(n_vocab,))
                logits = logits.astype(np.float64)
                top = logits.max()
                total = top + math.log(np.exp(logits - top).sum())
                results.append(float(logits[ids[i + k + 1]] - total))

    def _refill(self, ids, end):
        """Fill memory with the half window of tokens before ids[end]."""
        ctx, batch = self.llama._ctx, self.llama._batch
        ctx.kv_cache_seq_rm(-1, 0, -1)
        self._first = max(0, end - self.n_ctx // 2)
        recent = ids[self._first : end]
        for j in range(0, len(recent), self.BATCH):
            batch.set_batch(recent[j : j + self.BATCH], j, False)
            ctx.decode(batch)
        self._held = len(recent)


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


def finished_text(before_cursor):
    """Drop the word still being typed."""
    return UNFINISHED_WORD.sub("", before_cursor)


def panel(paragraphs):
    """The three scores, then each word of the latest sentence."""
    if not paragraphs:
        return "Scores appear when you finish a word."
    paragraph = paragraphs[-1]
    sentence = paragraph.sentences[-1]
    word = sentence.words[-1]
    totals = "     ".join(
        f"{name}: {format_score(item.score)}"
        for name, item in (
            ("word", word),
            ("sentence", sentence),
            ("paragraph", paragraph),
        )
    )
    # Newest first, so the latest words stay visible in a small window.
    words = "  ·  ".join(
        f"{w.text} {format_score(w.score)}" for w in reversed(sentence.words)
    )
    return f"{totals}\n\n{words}"


def make_editor(load_model, path=None, model_name=""):
    """Build the terminal editor. load_model() is called in the background."""
    from textual.app import App
    from textual.binding import Binding
    from textual.widgets import Footer, Header, Static, TextArea

    class Editor(App):
        TITLE = "Improbable Malapropisms"
        CSS = """
        TextArea { height: 1fr; }
        #scores { height: 8; border: round $accent; padding: 0 1; }
        """
        BINDINGS = [
            Binding("ctrl+s", "save", "Save", priority=True),
            Binding("ctrl+q", "leave", "Quit", priority=True),
        ]

        def compose(self):
            exists = path is not None and path.exists()
            text = path.read_text(encoding="utf-8-sig") if exists else ""
            self.saved_text = text
            yield Header()
            yield TextArea(text, soft_wrap=True)
            yield Static("Loading the model ...", id="scores", markup=False)
            yield Footer()

        def on_mount(self):
            self.model = None
            self.busy = True
            self.scored = None
            self.quit_warned = False
            self.path = path
            name = path.name if path else "new text"
            self.sub_title = f"{name} · {model_name}"
            self.saved_text = self.query_one(TextArea).text
            self.query_one(TextArea).focus()
            self.run_worker(self.load, thread=True)

        def load(self):
            try:
                model = load_model()
            except Exception as error:
                self.call_from_thread(self.say, f"Could not load the model: {error}")
            else:
                self.call_from_thread(self.loaded, model)

        def loaded(self, model):
            self.model = model
            self.busy = False
            self.rescore()

        def say(self, message):
            self.query_one("#scores", Static).update(message)

        def on_text_area_changed(self):
            self.quit_warned = False
            self.rescore()

        def on_text_area_selection_changed(self):
            self.rescore()

        def target(self):
            area = self.query_one(TextArea)
            return finished_text(
                area.document.get_text_range((0, 0), area.cursor_location)
            )

        def rescore(self):
            # One scoring job at a time: the model is not safe to share. When it
            # ends, it starts again if the text has moved on.
            if self.busy:
                return
            text = self.target()
            if text == self.scored:
                return
            self.busy = True
            self.run_worker(lambda: self.work(text), thread=True)

        def work(self, text):
            try:
                message = panel(score(text, self.model))
            except Exception as error:
                message = f"Could not score this text: {error}"
            self.call_from_thread(self.show, text, message)

        def show(self, text, message):
            self.say(message)
            self.scored = text
            self.busy = False
            self.rescore()

        def action_save(self):
            text = self.query_one(TextArea).text
            if self.path is None:
                # Named by the time, so it does not overwrite earlier writing.
                now = datetime.datetime.now()
                self.path = Path(f"writing-{now:%Y-%m-%d-%H%M%S}.txt")
                self.sub_title = f"{self.path.name} · {model_name}"
            partial = self.path.with_name(self.path.name + ".part")
            try:
                partial.write_text(text, encoding="utf-8")
                os.replace(partial, self.path)
            except OSError as error:
                self.notify(f"Not saved: {error}", severity="error", markup=False)
                return
            self.saved_text = text
            self.quit_warned = False
            self.notify(f"Saved {self.path.name}", markup=False)

        def action_leave(self):
            unsaved = self.query_one(TextArea).text != self.saved_text
            if unsaved and not self.quit_warned:
                self.quit_warned = True
                self.notify(
                    "Unsaved changes. Ctrl+S saves; Ctrl+Q again quits without saving.",
                    severity="warning",
                )
                return
            self.exit()

    return Editor()


def show_progress(blocks, block_size, total):
    if total > 0:
        percent = min(100, blocks * block_size * 100 // total)
        print(f"\r{percent}% of {total / 1e6:.0f} MB", end="", flush=True)


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"Downloading the model to {path} (only needed once) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial, show_progress)
    except OSError as error:
        sys.exit(f"\nDownload failed: {error}\nCheck your connection and try again.")
    print()
    with partial.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        partial.unlink()
        sys.exit("The downloaded file is not the expected model. Nothing was saved.")
    os.replace(partial, path)
    print("Done. Scoring now works offline.")


def ensure_model(path):
    """Fetch the default model if it is missing."""
    if path.is_file():
        return
    if path != DEFAULT_MODEL:
        sys.exit(f"No model at {path}.")
    download(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the model (once)")
    writing = commands.add_parser("write", help="edit a file with live scores")
    writing.add_argument("file", type=Path, nargs="?")
    scoring = commands.add_parser("score", help="score a text file")
    scoring.add_argument("file", type=Path)
    args = parser.parse_args(argv)

    if args.command == "download":
        download(args.model)
        return
    if args.command == "write":
        ensure_model(args.model)
        make_editor(lambda: LlamaModel(args.model), args.file, args.model.stem).run()
        return
    text = args.file.read_text(encoding="utf-8-sig")
    ensure_model(args.model)
    paragraphs = score(text, LlamaModel(args.model))
    print(report(paragraphs) if paragraphs else "No words to score.")


if __name__ == "__main__":
    main()
