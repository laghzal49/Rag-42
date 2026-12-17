"""Check that chunks retain exact file coordinates and a valid size bound."""

import tempfile
import unittest
from pathlib import Path

from src.chunking import Chunker


class ChunkerTests(unittest.TestCase):
    def test_invalid_chunk_bounds_are_rejected(self) -> None:
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                Chunker(size)

    def test_crlf_and_unicode_coordinates_match_the_file(self) -> None:
        text = '# Notes\r\n\r\nCafé 🌿\r\nSecond line.\r\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "notes.md"
            path.write_bytes(text.encode("utf-8"))
            chunks = Chunker(12).chunk_file(path, root)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            start = chunk.first_character_index
            end = chunk.last_character_index
            self.assertEqual(chunk.file_path, "notes.md")
            self.assertEqual(chunk.text, text[start:end])
            self.assertLessEqual(end - start, 12)
