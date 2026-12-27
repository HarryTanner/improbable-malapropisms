# Build plan

Status: the scorer for text files (milestones 1 and 2) is built. The live editor is not.

## What we are building

A Python script that runs a small language model on your own computer. As you
type, it shows a probability score for each word, sentence and paragraph, judged
against everything written before it. **Lower means more improbable.** It does not show or suggest
next words.

Three rules:

1. **Offline.** After a one-time model download, nothing leaves the machine.
2. **The model never writes for you.**
3. **The score is a heuristic, not a target to chase.** Chasing low scores
   trends towards nonsense. The aim is improbable words that still carry viable
   ideas, and only the writer can judge that.

## What the writer sees

    ┌ Your writing (type here) ────────────────────────┐
    │ The battle had begun. Across the field drifted   │
    ├──────────────────────────────────────────────────┤
    │ word: 0.8     sentence: 9.5     paragraph: 14    │
    └──────────────────────────────────────────────────┘

The figures are invented to show the layout. Text can be opened from and saved
to a plain `.txt` or `.md` file.

## The score

The model gives each token a probability given all the text before it. A word's
score is the product over its tokens, as a percentage:

    S = 100 x P(token 1 | text before) x P(token 2 | text before) x ...

A sentence or paragraph score is the geometric mean of its word probabilities,
so a longer passage does not score lower just for being longer:

    S = 100 x (P(w1) x P(w2) x ... x P(wW)) ^ (1/W)

A paragraph score is taken over all its words, not by averaging its sentence
scores. A blank line ends a paragraph.

- S runs from 0 to 100. Lower means more improbable.
- Many words score far below 1, so show two significant figures (0.0042, not
  0.00).
- A word is scored once it is finished (space or punctuation). A half-typed word
  is not scored.
- The score belongs to one model. Show the model name beside saved scores.
- Editing earlier text changes the context, so later words are scored again.

## How the script runs

1. Load the model from a file on your computer.
2. You type. Finishing a word triggers scoring.
3. The model reads only the new text and records the probability of each token.
4. Tokens are grouped back into words, and words into sentences and paragraphs.
5. The three scores on screen update.

## Choices

| Part | Proposal | Reason |
|---|---|---|
| Model runner | `llama-cpp-python` with a GGUF file | Built for CPU use and much lighter to install than PyTorch |
| Model | A **base** model, starting with Qwen3-0.6B-Base, quantised | Chat-tuned models are trained to answer, which skews what they expect in prose |
| Alternative model | SmolLM2-360M | Smaller; compare on the same passages before fixing the default |
| Interface | `Textual` in the terminal | Multi-line editing and background work from one script |
| Layout of code | One script, `malapropisms.py`, plus tests | Matches "a simple piece of software" |

Both candidate models are published under Apache 2.0. Check each model card
before release.

## Known distortions

To state in the README: typos, names and invented words score as very
improbable. Famous quotations score as very probable.

## Keeping it responsive

- Run the model in a background worker. Typing must never wait for it.
- Drop any result that the text has moved past.
- Use the whole document as context, up to the model's limit. Reuse the model's
  cache for the unchanged start, so adding words only evaluates the new ones.
- Do not keep the full set of model outputs for every position. With
  `logits_all=True` the library stores one value per vocabulary entry per
  context position, which can reach hundreds of megabytes or more. Record each
  token's log-probability as it is evaluated instead.

## Milestones

Each one is usable or testable on its own.

| # | Deliverable | Done when |
|---|---|---|
| 1 | The score function, tested with made-up probabilities | Word, sentence and paragraph scores are correct, including words made of several tokens |
| 2 | `python malapropisms.py score file.txt` prints word, sentence and paragraph scores | In "I'm thirsty, I'd like a glass of ...", "gravel" scores far lower than "water" |
| 3 | Check scores on real prose | Scores on known passages look sensible to a writer |
| 4 | Live terminal editor with all three scores, open and save | Typing a paragraph has no visible lag on the target computer |
| 5 | Setup: `download` command, install notes, offline check | A fresh machine works with the network switched off |
| 6 | Try it on real drafts, including the battle scene | Display and model choice are adjusted from what writers find |

## Testing

- The score function, word splitting and cache reuse are tested with a small
  fake model, so tests run in seconds with no download.
- A few checks run against the real model, comparing rankings and not exact
  numbers, which vary between machines.

## Risks

- **Installation.** PyPI provides `llama-cpp-python` 0.3.38 as source code, so a
  plain `pip install` needs a C++ compiler. The project also has a prebuilt CPU
  package index; check it covers your system and Python version. This is the
  most likely place for a writer to get stuck.
- **Speed.** Not yet measured. Milestone 2 should time it before the editor is
  built.
- **Small models know less.** They may treat a sound historical detail as
  improbable. The tool cannot do what Caroline Lawrence did and ask whether the
  smoke makes sense.

## Questions for you

1. Which computer and operating system should this run well on?
2. Is English enough to start with?
