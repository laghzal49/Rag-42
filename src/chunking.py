"""Module for AST-aware Python, Markdown, and plain-text file chunking."""

import ast
import re
import sys
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

Span = tuple[int, int]


class Chunk(BaseModel):
    """Represents a single retrievable text snippet from a file.

    Attributes:
        file_path: Relative path to the original source file.
        first_character_index: Zero-based starting character index.
        last_character_index: Zero-based ending character index.
        text: Extracted raw text content of the chunk.
    """

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str


class Chunker:
    """Handles splitting source code, markdown, and text files into spans."""

    DEF_NODES: ClassVar[tuple[type[ast.AST], ...]] = (
        ast.ClassDef,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
    )
    HEADING_RE: ClassVar[re.Pattern[str]] = re.compile(r"^#{1,6}\s")
    FENCE_RE: ClassVar[re.Pattern[str]] = re.compile(r"^(```|~~~)")

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the Chunker instance.

        Args:
            max_chunk_size: Maximum allowed character length for any chunk.
        """
        self.max_chunk_size = max_chunk_size

    @staticmethod
    def line_offsets(source: str) -> list[int]:
        """Calculate the starting character index of every line in source.

        Args:
            source: Raw string content of the source file.

        Returns:
            List of line-start character indices.
        """
        offs = [0]
        for line in source.split("\n"):
            offs.append(offs[-1] + len(line) + 1)
        return offs

    @staticmethod
    def node_span(node: ast.stmt, offs: list[int], source: str) -> Span:
        """Extract character boundaries for an AST node, including decorators.

        Args:
            node: AST statement node to measure.
            offs: Pre-calculated line-start offsets.
            source: Raw source text.

        Returns:
            A tuple of (start_index, end_index).

        Raises:
            ValueError: If node lacks end line or column offset metadata.
        """
        decorators = getattr(node, "decorator_list", [])
        start_line = decorators[0].lineno if decorators else node.lineno
        start = offs[start_line - 1]

        if node.end_lineno is None or node.end_col_offset is None:
            raise ValueError("Node lacks line/col location information.")

        line_start = offs[node.end_lineno - 1]
        col = node.end_col_offset
        return start, line_start + col

    def split_span(self, source: str, start: int, end: int) -> list[Span]:
        """Subdivide a text window exceeding max_chunk_size into smaller spans.

        Args:
            source: Complete raw file string.
            start: Start index of target window.
            end: End index of target window.

        Returns:
            List of sliced Span tuples.
        """
        spans = []
        pos = start
        while end - pos > self.max_chunk_size:
            window = source[pos: pos + self.max_chunk_size]
            cut = window.rfind("\n\n")
            if cut != -1:
                cut += 2
            else:
                cut = window.rfind("\n") + 1

            if cut <= 0:
                cut = self.max_chunk_size

            spans.append((pos, pos + cut))
            pos += cut

        if pos < end:
            spans.append((pos, end))
        return spans

    def fill_gaps(self, spans: list[Span], source: str) -> list[Span]:
        """Merge gaps between spans to ensure total source coverage.

        Args:
            spans: List of disjoint character boundary tuples.
            source: Complete raw file string.

        Returns:
            List of contiguous Span tuples.
        """
        filled: list[Span] = []
        pos = 0

        for start, end in spans:
            if start > pos:
                if filled and (start - filled[-1][0]) <= self.max_chunk_size:
                    filled[-1] = (filled[-1][0], start)
                elif source[pos:start].strip():
                    filled.extend(self.split_span(source, pos, start))
            filled.append((start, end))
            pos = end

        if pos < len(source):
            if filled and (len(source) - filled[-1][0]) <= self.max_chunk_size:
                filled[-1] = (filled[-1][0], len(source))
            elif source[pos:].strip():
                filled.extend(self.split_span(source, pos, len(source)))

        return filled

    def build_chunks(
        self, spans: list[Span], source: str, file_path: str
    ) -> list[Chunk]:
        """Build Chunk objects from spans, dropping empty whitespace.

        Args:
            spans: List of boundary tuples.
            source: Complete raw file text.
            file_path: Relative string path to original file.

        Returns:
            Validated list of Chunk Pydantic instances.
        """
        chunks = []
        for start, end in self.fill_gaps(spans, source):
            text = source[start:end]
            if text.strip():
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        first_character_index=start,
                        last_character_index=end,
                        text=text,
                    )
                )
        return chunks

    def emit_stmts(
        self,
        stmts: list[ast.stmt],
        spans: list[Span],
        source: str,
        offs: list[int],
    ) -> None:
        """Group consecutive simple statements or dispatch defs/classes.

        Args:
            stmts: List of AST statements to process.
            spans: Mutable accumulator list for output spans.
            source: Raw file source string.
            offs: Pre-calculated line offset indices.
        """
        misc: list[ast.stmt] = []

        def flush() -> None:
            if misc:
                first, _ = self.node_span(misc[0], offs, source)
                _, last = self.node_span(misc[-1], offs, source)
                if last - first <= self.max_chunk_size:
                    spans.append((first, last))
                else:
                    spans.extend(self.split_span(source, first, last))
                misc.clear()

        for node in stmts:
            if isinstance(node, self.DEF_NODES):
                flush()
                self.emit_def(node, spans, source, offs)
                continue

            start, end = self.node_span(node, offs, source)
            if end - start > self.max_chunk_size:
                flush()
                spans.extend(self.split_span(source, start, end))
                continue

            if (
                misc
                and end - self.node_span(misc[0], offs, source)[0]
                > self.max_chunk_size
            ):
                flush()

            misc.append(node)
        flush()

    def emit_def(
        self,
        node: ast.stmt,
        spans: list[Span],
        source: str,
        offs: list[int],
    ) -> None:
        """Chunk class or function definitions logically by AST boundaries.

        Args:
            node: FunctionDef, AsyncFunctionDef, or ClassDef node.
            spans: Mutable accumulator list for output spans.
            source: Raw file source string.
            offs: Pre-calculated line offset indices.
        """
        start, end = self.node_span(node, offs, source)
        if end - start <= self.max_chunk_size:
            spans.append((start, end))
            return

        if isinstance(node, ast.ClassDef) and node.body:
            body_start = self.node_span(node.body[0], offs, source)[0]
            spans.extend(self.split_span(source, start, body_start))
            first_body = len(spans)

            self.emit_stmts(node.body, spans, source, offs)

            if len(spans) > first_body:
                h_start, h_end = spans[first_body - 1]
                b_start, b_end = spans[first_body]
                if (
                    h_end == b_start
                    and b_end - h_start <= self.max_chunk_size
                ):
                    spans[first_body - 1: first_body + 1] = [(h_start, b_end)]
        else:
            spans.extend(self.split_span(source, start, end))

    def chunk_python(self, source: str, file_path: str) -> list[Chunk]:
        """Perform AST-guided chunking on Python code files.

        Args:
            source: Raw Python source code string.
            file_path: Relative target file path string.

        Returns:
            List of generated Chunk objects.
        """
        try:
            tree = ast.parse(source)
        except SyntaxError as err:
            print(
                f"SyntaxError in {file_path}, falling back to text: {err}",
                file=sys.stderr,
            )
            return self.chunk_text(source, file_path)

        offs = self.line_offsets(source)
        spans: list[Span] = []
        self.emit_stmts(tree.body, spans, source, offs)
        return self.build_chunks(spans, source, file_path)

    def chunk_markdown(self, source: str, file_path: str) -> list[Chunk]:
        """Chunk Markdown documentation files based on header lines.

        Args:
            source: Raw Markdown content string.
            file_path: Relative target file path string.

        Returns:
            List of generated Chunk objects.
        """
        offs = self.line_offsets(source)
        starts = [0]
        in_fence = False

        for i, line in enumerate(source.split("\n")):
            if self.FENCE_RE.match(line.lstrip()):
                in_fence = not in_fence
            elif not in_fence and self.HEADING_RE.match(line) and offs[i] > 0:
                starts.append(offs[i])
        starts.append(len(source))

        spans: list[Span] = []
        cur_start = 0
        cur_end = 0

        for i in range(len(starts) - 1):
            sec_start, sec_end = starts[i], starts[i + 1]
            if sec_end - cur_start <= self.max_chunk_size:
                cur_end = sec_end
                continue

            if cur_end > cur_start:
                spans.append((cur_start, cur_end))

            cur_start, cur_end = sec_start, sec_end
            if sec_end - sec_start > self.max_chunk_size:
                spans.extend(self.split_span(source, sec_start, sec_end))
                cur_start = cur_end = sec_end

        if cur_end > cur_start:
            spans.append((cur_start, cur_end))

        return self.build_chunks(spans, source, file_path)

    def chunk_text(self, source: str, file_path: str) -> list[Chunk]:
        """Perform generic line/blank-line text chunking on arbitrary files.

        Args:
            source: Plain-text string content.
            file_path: Relative target file path string.

        Returns:
            List of generated Chunk objects.
        """
        spans = self.split_span(source, 0, len(source))
        return self.build_chunks(spans, source, file_path)

    def chunk_file(self, path: Path, repo_root: Path) -> list[Chunk]:
        """Read a file on disk and route it to the appropriate chunk strategy.

        Args:
            path: Target file Path instance.
            repo_root: Root path used to derive relative file path.

        Returns:
            List of Chunk instances derived from the target file.
        """
        try:
            with open(path, encoding="utf-8", errors="replace") as file_obj:
                content = file_obj.read()
        except OSError as err:
            print(f"Skipping {path}: {err}", file=sys.stderr)
            return []

        rel_path = str(path.relative_to(repo_root))

        if path.suffix == ".py":
            return self.chunk_python(content, rel_path)
        if path.suffix in (".md", ".markdown"):
            return self.chunk_markdown(content, rel_path)

        return self.chunk_text(content, rel_path)
