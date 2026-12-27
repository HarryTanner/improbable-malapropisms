import os
import tempfile
import unittest
from pathlib import Path

import malapropisms as m
from tests.test_scorer import FakeModel

try:
    from textual.widgets import Static, TextArea
except ImportError:
    TextArea = None


class FinishedTextTests(unittest.TestCase):
    def test_word_being_typed_is_left_out(self):
        self.assertEqual(m.finished_text("The smo"), "The ")
        self.assertEqual(m.finished_text("I don'"), "I ")
        self.assertEqual(m.finished_text("The smoke."), "The smoke.")
        self.assertEqual(m.finished_text("The smoke "), "The smoke ")


@unittest.skipIf(TextArea is None, "textual is not installed")
class EditorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "story.txt"

    async def settle(self, app, pilot):
        for _ in range(3):
            await pilot.pause()
            await app.workers.wait_for_complete()
        return str(app.query_one("#scores", Static).render())

    async def test_type_score_save_and_quit(self):
        app = m.make_editor(FakeModel, self.path)
        async with app.run_test() as pilot:
            self.assertIn("finish a word", await self.settle(app, pilot))
            await pilot.press(*"Smoke", "space", *"[dri")
            shown = await self.settle(app, pilot)
            self.assertIn("Smoke", shown)
            self.assertNotIn("dri", shown)
            await pilot.press("ctrl+q")
            self.assertTrue(app.is_running)
            await pilot.press("ctrl+s")
            self.assertEqual(self.path.read_text(encoding="utf-8"), "Smoke [dri")
            await pilot.press("ctrl+q")
            await pilot.pause()
            self.assertFalse(app.is_running)

    async def test_saving_without_a_file_name_makes_one(self):
        folder = self.path.parent
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder)
        app = m.make_editor(FakeModel)
        async with app.run_test() as pilot:
            await self.settle(app, pilot)
            await pilot.press(*"Hi", "ctrl+s")
            await pilot.press("ctrl+s")
        (saved,) = folder.glob("writing-*.txt")
        self.assertEqual(saved.read_text(encoding="utf-8"), "Hi")

    async def test_opens_a_file_and_scores_up_to_the_cursor(self):
        self.path.write_text("One. Two three.\n", encoding="utf-8")
        app = m.make_editor(FakeModel, self.path)
        async with app.run_test() as pilot:
            app.query_one(TextArea).move_cursor((0, 4))
            shown = await self.settle(app, pilot)
            self.assertIn("One", shown)
            self.assertNotIn("Two", shown)


if __name__ == "__main__":
    unittest.main()
