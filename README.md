# NeuralNotes

A local study assistant that lets you ask questions about your PDF textbooks and papers. Ingest your course materials once, then query them in plain English — summaries, definitions, exam prep, and follow-up questions grounded in the actual text.

Built for students who want AI help that cites *your* readings, not the open internet.

## What it does

NeuralNotes uses [RAG](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) (retrieval-augmented generation):

1. **Ingest** — Your PDF is split into chunks, embedded locally, and stored in a vector database.
2. **Retrieve** — When you ask a question, the most relevant passages are pulled from your materials.
3. **Rerank** — A reranker re-orders those passages so the best ones reach the LLM first.
4. **Answer** — An LLM summarizes or explains using only the retrieved context, with page citations.

```
PDF textbook  →  ingest.py  →  vector_db (local)
                                    ↓
Your question  →  query.py  →  retrieve → rerank → LLM  →  answer + sources
```

## Use cases

- **Chapter summaries** — *"Summarize Chapter 3. What are the main ideas?"*
- **Concept checks** — *"Explain the difference between supervised and unsupervised learning."*
- **Exam prep** — *"What are the key definitions I need to know from Section 2.4?"*
- **Follow-ups** — *"Can you give an example of that?"* (on material already in your PDFs)

Answers are tied to ingested pages so you can verify them in the source.

## Quick start

### Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/) API key (free-tier models work)

### Setup

```bash
git clone https://github.com/itsJonnie/NeuralNotes.git
cd NeuralNotes

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY
```

### Ingest a PDF

Point at any PDF on your machine — it does not need to live in the `data/` folder:

```bash
python src/ingest.py "/path/to/your/textbook.pdf"
python src/ingest.py data/Why-Johnny-Cant-Prompt.pdf   # sample paper included
```

Re-run ingest for each new book or chapter PDF you want to add. The first run downloads a small embedding model (~90 MB) and may take a few minutes for large textbooks.

### Ask questions

```bash
python src/query.py "What does the paper say about why people struggle with prompting?"

python src/query.py "Summarize Chapter 1 of Artificial Intelligence: A Modern Approach. What are the key topics?"
```

Each response includes an **Answer** and **Sources used** with file path and page number.

## Configuration

Set these in `.env` (see `.env.example`):

| Variable | Description |
|----------|-------------|
| `OPENROUTER_API_KEY` | Your API key from [openrouter.ai/keys](https://openrouter.ai/keys) |
| `OPENROUTER_MODEL` | LLM slug, e.g. `deepseek/deepseek-v4-flash`. Browse models at [openrouter.ai/models](https://openrouter.ai/models) |

Embeddings run **locally** via HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) — no extra API key required for search.

## Project structure

```
NeuralNotes/
├── src/
│   ├── ingest.py      # Load a PDF and build the vector index
│   └── query.py         # Ask questions against ingested material
├── data/                # Optional folder for sample / local PDFs
├── vector_db/           # Generated index (gitignored — rebuild with ingest)
├── requirements.txt
├── .env.example
└── README.md
```

## Tips for better results

- **Be specific** — Include the book title, chapter, or section when you can.
- **Ingest before you query** — If nothing comes back, confirm the PDF was ingested (`vector_db/` should exist after ingest).
- **Check the sources** — If pages look wrong, the retriever may have missed the right section; try rephrasing or naming the chapter explicitly.
- **Avoid `openrouter/free`** — The auto-routed free model can return empty answers. Pick a named model in `.env` instead.

## Limitations

- Retrieval is semantic, not structural — asking for "Chapter 1" does not guarantee chunks from that chapter unless the text matches well.
- Large textbooks produce thousands of chunks; very broad questions may pull from the wrong sections.
- The LLM only sees retrieved passages, not the full book — quality depends on retrieval.
- Not a substitute for reading; use it to review, clarify, and drill material you are already working through.

## License

Use and modify freely. PDFs you ingest are your own responsibility — only add materials you have the right to use.
