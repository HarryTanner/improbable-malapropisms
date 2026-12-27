# Build plan

Status: proposal. No app code has been written yet.

## What we are building

A Python script that runs a small language model on your own computer. As you
type, it shows one probability score for each sentence, judged against
everything written before it. **Lower means more improbable, and the writer aims
low.** It does not show or suggest next words.

Three rules:

1. **Offline.** After a one-time model download, nothing leaves the machine.
2. **The model never writes for you.**
3. **A low score is a prompt to think, not proof of good writing.** Nonsense
   scores low too. Only the writer can judge whether an image is really seen.

## What the writer sees

    ┌ Your writing (type here) ────────────────────────┐
    │ The battle had begun. Across the field drifted   │
    ├──────────────────────────────────────────────────┤
    │ this sentence: 9.5        previous: 16.8         │
    └──────────────────────────────────────────────────┘

The figures are invented to show the layout. Text can be opened from and saved
to a plain `.txt` or `.md` file.

## The score

Designed backwards, from the number the writer should see to what the model has
to supply.

**What it must do**

- Go down as the wording becomes more improbable.
- Not fall just because a sentence is longer.
- Depend on everything written before the sentence.
- Stay steady enough to read while the sentence is being typed.
- Not let one typo decide the result.

**1. Each word.** The model gives each token a probability given all the text
before it. A word's surprisal is the sum over its tokens:

    h_w = - sum of ln P(token | everything before it)

**2. Each sentence.** Multiplying word probabilities gives the probability of
the sentence, but it shrinks with every word, so long sentences would win
automatically. Take the geometric mean per word instead:

    S = 100 x (P(w1) x P(w2) x ... x P(wW)) ^ (1/W)

S runs from 0 to 100 and reads as "the probability of a typical word here".

Example with invented probabilities: four words at 0.5, 0.2, 0.02 and 0.4 give
S = 16.8. Make the third word ten times less likely and S = 9.5.

**3. Two corrections.** A limit `c` on any one word, so a typo cannot swamp the
sentence. A weight of `m` imaginary ordinary words, so the score does not swing
wildly on the first word or two:

    H = ( sum of min(h_w, c)  +  m x h0 ) / ( W + m )
    S = 100 x exp(-H)

`h0` is the average word surprisal of ordinary prose.

| Setting | Starting guess | How to fix it |
|---|---|---|
| `c` | 13.8 (a one in a million word) | Check against real typos and rare names |
| `m` | 3 words | Watch how much the live score jumps |
| `h0` | not guessed | Measure on public-domain prose with the chosen model |

**4. Working backwards from a target.** To finish a sentence at a target score
S*, its average must reach H* = -ln(S* / 100). After W words, the next word
needs

    h_next >= H* x (W + 1 + m) - (sum so far) - m x h0

A result of zero or less means any word will do. A result above `c` means one
word cannot get there. This lets us test the settings: for a chosen target, is
what it asks of a writer reasonable?

**When it updates**

- After each finished word (space or punctuation). A half-typed word is not
  scored.
- The score belongs to one model. Show the model name beside saved scores.
- Editing an earlier sentence changes the context, so later sentences are
  scored again.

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

## The score

For a word made of one or more tokens, given all the text before it:

    surprisal (bits) = - sum of log2 P(token | everything before it)

- Show bits and the plainer "1 in N".
- Score a word only once it is finished (space or punctuation), so half-typed
  words do not flash as wildly improbable.
- Sentence score: mean bits per word, with the spikiest words listed. A mean
  alone hides one brilliant word in a plain sentence.
- Colour bands: set them from real prose, not guesses. Run a few public-domain
  passages through the model and use percentiles.
- The score belongs to one model. Show the model name beside saved scores.

Known distortions, to state in the README: typos, names and invented words score
as very improbable. Famous quotations score as very predictable.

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
| 1 | The score function, tested with made-up probabilities | It meets the five requirements above |
| 2 | `python malapropisms.py score file.txt` prints a score per sentence | In "I'm thirsty, I'd like a glass of ...", "gravel" scores far lower than "water" |
| 3 | `h0`, `c` and `m` set from real prose | Scores on known passages look sensible to a writer |
| 4 | Live editor with sentence scores, open and save | Typing a paragraph has no visible lag on the target computer |
| 5 | Setup: `download` command, install notes, offline check | A fresh machine works with the network switched off |
| 6 | Try it on real drafts, including the battle scene | Settings and model choice are adjusted from what writers find |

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
2. Is 0 to 100, low being the aim, the scale you want?
3. Is a terminal window acceptable, or do your writers need a desktop window?
4. Is English enough to start with?
