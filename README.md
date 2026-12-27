There are two ways to read: probabilistically and conceptually. Using probabilistic reading, I can say that "I'm thirsty, I'd like a glass of []" is likely to be replaced by a liquid. We use this form of reading to fill in the gaps all the time and to read fast. The trade-off is we understand on a shallow level. By contrast, conceptual reading is when we build ideas in our heads taking cues from the words. Conceptual reading is slower, more rewarding, and provides a richer basis for thoughts.

Once, I was writing an ancient battle scene for one of my books and the brilliant children's author Caroline Lawrence was kind enough to read it and give me her feedback, what she said has stuck with me forever and become foundational to my writing process. She looked at the first paragraph and asked, "where did the smoke come from?". I had a line where smoke drifted across the battlefield. She continued: "there were no cannons in ancient battles, no guns, and no fires until after the battle for the most part, so why smoke?". She followed up: "you have to be able to see everything". I came to understand that she was encouraging me to make sure every idea, every concept, every image was really in my head. She was encouraging me to write conceptually. I had written smoke because it seemed probabilistically likely to be in a battle. That was lazy writing. Caroline transformed my writing that day and her advice is key to the idea behind this software.

To help writers engage in conceptual writing, I have developed this simple piece of software. It works completely offline in a Python script on your computer. As you type into the terminal, a live probability score is generated for each word, sentence and paragraph: the lower the score, the more improbable your wording. It's important that this is a heuristic tool which may encourage you to deepen your thinking, not an exhortation to be intentionally improbable (which trends towards nonsense). The middle way is words that are improbable but still represent viable ideas. This tool helps you to achieve that. Embrace your weird.

## Getting started

You need Python 3.11 or newer. On a Mac or Linux:

```bash
git clone https://github.com/HarryTanner/improbable-malapropisms.git
cd improbable-malapropisms
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python malapropisms.py write
```

On Windows, use `python` instead of `python3`, and `.venv\Scripts\activate` instead of the `source` line. The script has so far been tested only on Linux.

The first run downloads the model (about 640 MB). After that no internet connection is needed. Next time, go into the folder, run the `source` (or `activate`) line, then the last command.

## Using it

| Command | What it does |
|---|---|
| `python malapropisms.py write` | Opens a blank editor with live scores |
| `python malapropisms.py write story.txt` | The same, opening `story.txt`, or creating it when you save |
| `python malapropisms.py score story.txt` | Prints the score of every word, sentence and paragraph in a file |
| `python malapropisms.py download` | Fetches the model without starting anything else |

In the editor you write in the top part of the screen. The box underneath shows the latest word, sentence and paragraph scores, followed by each word of the current sentence, newest first.

- `Ctrl+S` saves. If you gave no file name, a file such as `writing-2026-12-27-120000.txt` is created in the folder you are in.
- `Ctrl+Q` quits. With unsaved writing, press it twice to quit without saving.
- A word is scored once you type a space or punctuation after it.
- The scores follow your cursor. Move back to an earlier sentence to see its scores.
- Leave a blank line to start a new paragraph. A single line break does not start one.

## How it works

A language model is a program that has read a great deal of text and, given the words so far, gives a probability to everything that could come next. This script uses those probabilities to judge what you wrote. It never suggests or writes anything.

1. **Your text is cut into tokens.** A token is a word or a piece of a word.
2. **The model reads it from the start.** At each point it records the probability it gave to the token you actually wrote, knowing only what came before. Nothing after a word affects its score.
3. **Tokens are joined back into words.** A word's probability is the probabilities of its tokens multiplied together.
4. **Words are combined into sentences and paragraphs** using the geometric mean (below).

While you type, the model reads only what is new, so the scores keep up.

The model is Qwen3-0.6B-Base, from Alibaba's Qwen team. It is a "base" model: it has learned to continue text, not to hold a conversation. It runs on your own computer, and your writing is not sent anywhere. It is stored in `.cache/improbable-malapropisms` in your home folder.

## How to read the scores

Every score runs from 0 to 100. **Lower means more improbable.**

### Word score

The chance, as a percentage, that the model gave your word at that point.

| Score | Roughly |
|---|---|
| 50 | 1 in 2 |
| 10 | 1 in 10 |
| 1 | 1 in 100 |
| 0.01 | 1 in 10,000 |
| 0.0001 | 1 in 1,000,000 |

Scores bunch up at very different sizes, so count the zeros more than the digits. The gap between 40 and 60 means little. The gap between 1 and 0.001 is large: the second word is a thousand times less expected.

Grammatical words such as "the" and "of" usually score high. That is normal and not a fault in your writing.

### Sentence and paragraph scores

These are the geometric mean of the word scores: multiply the word probabilities together, then take the root for the number of words. It reads as "how probable a typical word here was".

- A long sentence does not score lower just for being long.
- One very improbable word pulls the whole score down.
- A paragraph score is worked out from all its words, not by averaging its sentences.

### Examples

These are real results from the model. Yours may differ very slightly from one computer to another.

| Text | Word in question | Its score | Sentence score |
|---|---|---|---|
| I'm thirsty, I'd like a glass of **water**. | water | 53 | 1.9 |
| I'm thirsty, I'd like a glass of **gravel**. | gravel | 0.000021 | 0.30 |
| The sun **rose** over the hills. | rose | 0.47 | 1.9 |
| The sun **clattered** over the hills. | clattered | 0.000029 | 0.25 |
| The sun rose over the **hlils**. | hlils | 0.000000015 | 0.076 |
| The battle had begun. Across the field drifted **smoke**. | smoke | 1.4 | 0.36 |
| The battle had begun. Across the field drifted **dust**. | dust | 0.048 | 0.18 |

The last two are the story at the top of this page: after "drifted", the model finds smoke far more likely than dust.

### What a low score does and does not tell you

A low score says only that the model did not expect the word. In the table, a typo scores lowest of all. The score cannot tell a vivid image from a mistake or from nonsense.

So use it to ask questions:

- **A high score on a word that carries an image:** did you see this, or did you reach for the usual thing? Where did the smoke come from?
- **A very low score:** can you see it? Does it hold up in the world you are writing about? If so, keep it. If not, it is noise.

There is no correct number. It is more useful to compare two versions of the same sentence than to aim for a value.

## Things that affect scores

- **Opening words score very low.** With little or nothing before them, the model has little to go on. This pulls down the first sentence and paragraph, so do not read much into them.
- **Context changes everything.** A word scores according to all that precedes it. Repeat a phrase and it scores higher the second time. Edit an early line and later scores can change.
- **Names, invented words, rare terms and typos** score as very improbable.
- **Quotations and stock phrases** score as very probable.
- **The model is small.** It may treat a sound but specialist detail as improbable. It does not check facts.
- **Very long documents.** The model holds about 4,000 tokens, so far into a long piece it sees only the recent part, not everything before it.
- **Punctuation** is not scored itself, but it does affect the words after it.
- **Scores from different models cannot be compared.**

## Speed

On the 4-core Linux machine used for testing, each new word took under a tenth of a second. Opening a long file is slower, because the model has to read all of it once: about 22 seconds for 3,000 words and 65 seconds for 6,000.

## For developers

The script is `malapropisms.py`, and `PLAN.md` records the design. To run the tests:

```bash
python -m unittest tests.test_scorer tests.test_editor
```

`--model` uses a different GGUF file and goes before the command: `python malapropisms.py --model other.gguf write`.

## Licence

GNU General Public License v3. See `LICENSE`.
