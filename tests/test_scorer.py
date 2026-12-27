import math
import unittest

import malapropisms as m


class FakeModel:
    """One token per three bytes, each with a chosen log probability."""

    start_token = -1

    def __init__(self, logprob=math.log(0.5)):
        self.logprob = logprob
        self.parts = []

    def tokenize(self, data):
        self.parts = [data[i : i + 3] for i in range(0, len(data), 3)]
        return list(range(len(self.parts)))

    def piece(self, token):
        return self.parts[token]

    def logprobs(self, ids):
        return [self.logprob] * (len(ids) - 1)


class TokenModel(FakeModel):
    def __init__(self, tokens):
        self.tokens = tokens

    def tokenize(self, data):
        return list(range(len(self.tokens)))

    def piece(self, token):
        return self.tokens[token][0].encode()

    def logprobs(self, ids):
        return [math.log(p) for _, p in self.tokens]


class ScoreTests(unittest.TestCase):
    def test_word_multiplies_its_tokens_and_ignores_punctuation(self):
        model = TokenModel([("Sm", 0.5), ("oke", 0.2), (" drift", 0.1), (".", 0.001)])
        (paragraph,) = m.score("Smoke drift.", model)
        smoke, drift = paragraph.words
        self.assertAlmostEqual(smoke.score, 10)
        self.assertAlmostEqual(drift.score, 10)
        self.assertAlmostEqual(paragraph.score, 10)

    def test_passage_is_geometric_mean_over_words(self):
        probabilities = [0.5, 0.2, 0.02, 0.4]
        model = TokenModel([(t, p) for t, p in zip(["a", " b", " c", " d"], probabilities)])
        (paragraph,) = m.score("a b c d", model)
        self.assertAlmostEqual(paragraph.sentences[0].score, 16.8179, places=3)

    def test_paragraph_weights_words_not_sentences(self):
        model = TokenModel([("One", 0.01), (".", 1), (" Two", 0.5), (" three", 0.5)])
        (paragraph,) = m.score("One. Two three", model)
        self.assertEqual(len(paragraph.sentences), 2)
        self.assertAlmostEqual(paragraph.score, 100 * (0.01 * 0.25) ** (1 / 3))

    def test_paragraphs_and_wrapped_lines(self):
        paragraphs = m.score("The dust\nrose.\n\n\nIt fell.", FakeModel())
        self.assertEqual([p.text for p in paragraphs], ["The dust rose.", "It fell."])
        self.assertEqual([w.text for w in paragraphs[1].words], ["It", "fell"])

    def test_non_ascii_offsets(self):
        (paragraph,) = m.score("Caf\u00e9 na\u00efve \u2014 r\u00f4le.", FakeModel())
        self.assertEqual([w.text for w in paragraph.words], ["Caf\u00e9", "na\u00efve", "r\u00f4le"])
        self.assertTrue(all(w.logprob < 0 for w in paragraph.words))

    def test_sentence_splitting(self):
        text = 'Dr. Lawrence asked, "Why smoke?" she wondered. It was 3.5 miles.'
        self.assertEqual(len(list(m.sentence_spans(text))), 2)

    def test_nothing_to_score(self):
        self.assertEqual(m.score("...", FakeModel()), [])

    def test_format(self):
        self.assertEqual(m.format_score(31.4), "31")
        self.assertEqual(m.format_score(0.0042), "0.0042")
        self.assertEqual(m.format_score(0), "0")


if __name__ == "__main__":
    unittest.main()
