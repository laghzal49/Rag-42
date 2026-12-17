# Rag-42: early retrieval and generation prototype

An earlier 42 Network student project for codebase question answering. For the
maintained portfolio version, see [RAG Against the Machine](https://github.com/laghzal49/Rag-Against-the-machine).

This version indexes Python, Markdown and text with AST-aware chunking and
custom lexical BM25 retrieval. It can optionally pass retrieved source spans to
local Qwen for answer generation. It does not implement hybrid or vector search.

## Try retrieval on the included sample corpus

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv run --no-project --with fire --with tqdm --with pydantic python -m src index --data_path mini_corpus --lexical
uv run --no-project --with fire --with tqdm --with pydantic python -m src search "python" --k 3
```

These commands use the included `mini_corpus/` and do not load or download a
language model. The opt-in `--lexical` tokenizer uses case-folded words;
the existing default uses BERT tokenization and needs tokenizer files on
first use. Retrieval scores from the two tokenizers are not interchangeable.
Use `python -m src --help` in the same environment to list
commands. Without `--data_path`, indexing reads `data/raw/`. Rebuilding
replaces the local index in `data/processed/`.

## Optional generation and evaluation

Use `uv sync --locked` for the full inference environment, then
`uv run python -m src answer "python"`. Generation requires a compatible
PyTorch/Transformers environment and Qwen weights. It was not verified as part
of the retrieval-only smoke test. The bundled Linux evaluator is a separate
tool, not a Python module shipped by this repository; run it only if you trust
its origin and need to reproduce the original course evaluation.

Saved indexes use pickle. Build them locally; never load pickle files you
did not generate or otherwise trust. The legacy campus setup script and
symlinks are not needed for the portable sample commands above.

## Regression checks

`uv run --no-project --with fire --with tqdm --with pydantic python -m unittest discover -s tests`
checks positive chunk bounds, exact Unicode/CRLF character spans, and the
offline index/search CLI.
