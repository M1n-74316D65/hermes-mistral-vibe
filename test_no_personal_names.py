"""Test G1 (brief, renaming): no file of the repository holds a person's name or a private host or network
name, matched like `git grep -i -E` on the words below, case aside. The words are built from pieces, so that
this file does not hold them either.
"""
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORDS = tuple(word.encode("ascii") for word in ("adr" + "ien", "cir" + "kle", "elastic" + "ai", "mac" + "-studio",
                                                  "ts" + ".net"))
SKIPPED_DIRS = {".git", ".claude", ".vibe", ".agents", ".ruff_cache", "__pycache__"}


class NoPersonalNamesTest(unittest.TestCase):
    def files(self):
        found = []
        for folder, dirs, names in os.walk(ROOT):
            dirs[:] = sorted(name for name in dirs if name not in SKIPPED_DIRS)
            for name in sorted(names):
                path = Path(folder) / name
                if path == ROOT / "brief.md" or path.is_symlink():
                    continue
                found.append(path)
        return found

    def test_no_names(self):
        """G1: none of the five words, in any case, in any file name or file content of the tree."""
        self.assertEqual(len(WORDS), 5)
        files = self.files()
        self.assertGreater(len(files), 40)
        self.assertIn(ROOT / "vibe-acp-local", files)
        self.assertIn(ROOT / ".github" / "workflows" / "ci.yml", files)
        hits = []
        for path in files:
            text = (str(path.relative_to(ROOT)).encode("utf-8") + b"\n" + path.read_bytes()).lower()
            hits += [(str(path.relative_to(ROOT)), word.decode("ascii")) for word in WORDS if word in text]
        self.assertEqual(hits, [])

    def test_the_check_finds_each_word(self):
        """G1 (control): the same check finds each word written in any case inside a sentence."""
        for word in WORDS:
            for form in (word, word.upper(), word.title()):
                with self.subTest(form=form):
                    self.assertIn(word, (b"x " + form + b" y").lower())


if __name__ == "__main__":
    unittest.main()
