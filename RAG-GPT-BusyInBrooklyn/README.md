# RAG-GPT: Busy in Brooklyn Recipe Chatbot

A **Retrieval Augmented Generation (RAG)** chatbot that answers questions about recipes from [Busy in Brooklyn](https://busyinbrooklyn.com) — a food blog by Chanie that focuses on modernizing traditional food, one dish at a time.

Built using the [RAG-GPT](../RAG-GPT/) architecture from LLM-Zero-to-Hundred, adapted for web content scraping.

## Architecture

```
busyinbrooklyn.com
        │
        ▼
  ┌─────────────┐     ┌──────────────┐     ┌───────────┐
  │ Web Scraper  │────▶│ Text Chunker │────▶│ ChromaDB  │
  │ (BS4 + Req.) │     │ (LangChain)  │     │ VectorDB  │
  └─────────────┘     └──────────────┘     └─────┬─────┘
                                                  │
  ┌─────────────┐     ┌──────────────┐            │
  │  Gradio UI  │◀───▶│ DeepSeek RAG │◀───────────┘
  │  (Chat App) │     │  + Retrieval  │  similarity search
  └─────────────┘     └──────────────┘
```

**Pipeline:**
1. **Scrape** — Crawl busyinbrooklyn.com via sitemap or category pagination
2. **Chunk** — Split content with `RecursiveCharacterTextSplitter`
3. **Embed** — Vectorize locally with `GPTasty/TastyRecipeEmbedder` (recipe-specialized, free)
4. **Store** — Persist in ChromaDB
5. **Retrieve** — Similarity search on user queries (top-k)
6. **Generate** — DeepSeek synthesizes answers from retrieved content

## Setup

### 1. Install dependencies

```bash
cd RAG-GPT-BusyInBrooklyn
pip install -r requirements.txt
```

### 2. Configure DeepSeek API key

```bash
cp .env.example .env
# Edit .env and add your DeepSeek API key
# Get one at https://platform.deepseek.com/api_keys
```

### 3. Scrape and index

```bash
python src/scrape_and_index.py
```

This will:
- Crawl busyinbrooklyn.com and save content to `data/scraped/recipes.json`
- Build a ChromaDB vector database in `data/vectordb/chroma/`

**Options:**
```bash
# Scrape only (no indexing)
python src/scrape_and_index.py --scrape-only

# Re-index from existing scraped data (skip scraping)
python src/scrape_and_index.py --skip-scrape
```

### 4. Launch the chatbot

```bash
python src/app.py
```

Open http://localhost:7860 in your browser.

## Usage Examples

Once running, try asking:

- "What's a good recipe for challah?"
- "How do I make date bark?"
- "What are some easy chicken dinner ideas?"
- "Do you have a recipe for sushi salad?"
- "What desserts can I make for Shabbat?"
- "Give me a quick lunch recipe"

## Project Structure

```
RAG-GPT-BusyInBrooklyn/
├── configs/
│   └── app_config.yml          # All configuration settings
├── data/
│   ├── scraped/                # Scraped recipe JSON
│   └── vectordb/chroma/        # ChromaDB vector database
├── src/
│   ├── utils/
│   │   ├── load_config.py      # Configuration loader
│   │   ├── web_scraper.py      # Website crawler
│   │   ├── prepare_vectordb.py # Embedding + ChromaDB builder
│   │   ├── chatbot.py          # RAG chat logic
│   │   └── ui_settings.py      # Gradio UI helpers
│   ├── scrape_and_index.py     # Data pipeline entry point
│   └── app.py                  # Gradio web app
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration

All settings are in `configs/app_config.yml`:

| Setting | Default | Description |
|---------|---------|-------------|
| `llm_config.model` | `deepseek-chat` | DeepSeek model for chat |
| `llm_config.base_url` | `https://api.deepseek.com` | DeepSeek API endpoint |
| `embedding_model_config.model` | `GPTasty/TastyRecipeEmbedder` | Recipe-specialized local embedding model |
| `splitter_config.chunk_size` | `1500` | Characters per chunk |
| `splitter_config.chunk_overlap` | `300` | Overlap between chunks |
| `retrieval_config.k` | `4` | Number of chunks retrieved |
| `scraper_config.max_pages` | `500` | Max pages to scrape |
| `scraper_config.delay_between_requests` | `1.5` | Seconds between HTTP requests |

## Tech Stack

- **LLM:** DeepSeek (`deepseek-chat`) via OpenAI-compatible API
- **Embeddings:** `GPTasty/TastyRecipeEmbedder` (recipe-specialized, runs locally, free)
- **Vector Store:** ChromaDB
- **Scraping:** requests + BeautifulSoup4
- **Framework:** LangChain
- **UI:** Gradio
