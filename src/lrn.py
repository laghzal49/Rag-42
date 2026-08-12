from .retriever import Retriever
from pathlib import Path

# Test retriever
print("\n5. Testing Retriever...")
retriever = Retriever(Path("data/processed"))
sources = retriever.search_single("what is vLLM", top_k=3)

for i, source in enumerate(sources, 1):
    print(f"  {i}. {source.file_path}")
    print(
        f"     Characters: {source.first_character_index}-{source.last_character_index}"
    )
