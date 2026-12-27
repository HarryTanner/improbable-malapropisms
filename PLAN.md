# Build plan

Status: proposal. No code has been written yet.

## What we are building

A Python script that runs a small language model on your own computer. As you
type, it shows what the model expects to come next and scores how improbable
your wording was.

Three rules follow from the README:

1. **Offline.** After a one-time model download, nothing leaves the machine.
2. **The model never writes for you.** There is no accept-suggestion key.
3. **The score is a prompt to think, not a mark to maximise.** Nonsense is very
   improbable too. Only the writer can judge whether an image is really seen.

## What the writer sees

    ┌ The model expects ───────────────────────────────┐
    │ smoke 18%   dust 11%   the 7%   arrows 4%        │
    ├ Your writing (type here) ────────────────────────┤
    │ Across the battlefield drifted                   │
    ├──────────────────────────────────────────────────┤
    │ last word: 9.2 bits (about 1 in 590)             │
    │ this sentence: 6.1 bits per word                 │
    └──────────────────────────────────────────────────┘

The figures are invented to show the layout.

- Words are coloured by how surprising they were.
- A key hides the predictions until after each word is typed. Seeing them first
  can steer you towards them, or into dodging them by reflex.
- Text can be opened from and saved to a plain `.txt` or `.md` file.

## Choices

| Part | Proposal | Reason |
|---|---|---|
| Model runner | `llama-cpp-python` with a GGUF file | Built for CPU use and much lighter to install than PyTorch |
| Model | A **base** model, starting with SmolLM2-360M, quantised (under 0.4 GB) | Chat-tuned models are trained to answer, which skews what they expect in prose |
| Alternative model | Qwen3-0.6B-Base | Compare on the same passages before fixing the default |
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

## Predicting words

Models predict tokens, which are often pieces of words. To show whole words,
take the most likely first tokens and extend each until the word ends. The
percentage shown is the probability of that path. Merge duplicates.

## Keeping it responsive

- Run the model in a background worker. Typing must never wait for it.
- Update at word boundaries, and drop any result that the text has moved past.
- Reuse the model's cache for the unchanged start of the text. An edit in the
  middle re-evaluates only from the edit onwards.
- Feed the model a window of recent text (start at 1,024 tokens).
- Do not keep the full set of model outputs for every position. With
  `logits_all=True` the library stores one value per vocabulary entry per
  context position, which can reach hundreds of megabytes or more. Record each
  token's log-probability as it is evaluated instead.

## Milestones

Each one is usable or testable on its own.

| # | Deliverable | Done when |
|---|---|---|
| 1 | Scorer: `python malapropisms.py score file.txt` prints bits per word | In "I'm thirsty, I'd like a glass of ...", "water" scores far lower than "gravel" |
| 2 | Next-word predictions from the command line | The thirsty sentence suggests drinks |
| 3 | Live editor with predictions and scores | Typing a paragraph has no visible lag on the target computer |
| 4 | Blind mode, colouring, open and save | A real scene can be drafted and reopened |
| 5 | Setup: `download` command, install notes, offline check | A fresh machine works with the network switched off |
| 6 | Try it on real drafts, including the battle scene | Bands and model choice are adjusted from what writers find |

## Testing

- The scoring arithmetic, word splitting and cache reuse are tested with a small
  fake model, so tests run in seconds with no download.
- A few checks run against the real model, comparing rankings and not exact
  numbers, which vary between machines.

## Risks

- **Installation.** PyPI provides `llama-cpp-python` 0.3.38 as source code, so a
  plain `pip install` needs a C++ compiler. The project also has a prebuilt CPU
  package index; check it covers your system and Python version. This is the
  most likely place for a writer to get stuck.
- **Speed.** Not yet measured. Milestone 1 should time it before the editor is
  built.
- **Small models know less.** They may treat a sound historical detail as
  improbable. The tool cannot do what Caroline Lawrence did and ask whether the
  smoke makes sense.

## Questions for you

1. Which computer and operating system should this run well on?
2. Should predictions be visible while you type, or hidden until after each
   word? The plan assumes visible, with a key to hide them.
3. Is a terminal window acceptable, or do your writers need a desktop window?
4. Is English enough to start with?
