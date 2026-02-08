"""
Scrape Busy in Brooklyn and build the vector database.

Usage:
    cd RAG-GPT-BusyInBrooklyn
    python src/scrape_and_index.py              # scrape + index
    python src/scrape_and_index.py --skip-scrape # reindex from existing scraped data
"""

import argparse
import os
import sys

# Ensure src/ is on the path for imports
sys.path.insert(0, os.path.dirname(__file__))

from utils.load_config import LoadConfig
from utils.web_scraper import BusyInBrooklynScraper
from utils.prepare_vectordb import PrepareVectorDB


def main():
    parser = argparse.ArgumentParser(
        description="Scrape busyinbrooklyn.com and build a ChromaDB vector index."
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip scraping; reuse existing scraped JSON data.",
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only scrape the website; do not build the vector DB.",
    )
    args = parser.parse_args()

    cfg = LoadConfig()

    # --- Step 1: Scrape ---
    if not args.skip_scrape:
        print("=" * 60)
        print("STEP 1: Scraping busyinbrooklyn.com")
        print("=" * 60)
        scraper = BusyInBrooklynScraper(cfg)
        scraper.scrape()
        scraper.save()
    else:
        if not os.path.exists(cfg.scraped_data_path):
            print(
                f"Error: --skip-scrape was set but no scraped data found at "
                f"{cfg.scraped_data_path}"
            )
            sys.exit(1)
        print(f"Skipping scrape. Using existing data at {cfg.scraped_data_path}")

    if args.scrape_only:
        print("Done (scrape only).")
        return

    # --- Step 2: Build vector DB ---
    print()
    print("=" * 60)
    print("STEP 2: Building ChromaDB vector database")
    print("=" * 60)

    # Remove old vectorDB if it exists
    if os.path.exists(cfg.persist_directory):
        cfg.remove_directory(cfg.persist_directory)

    db_builder = PrepareVectorDB(cfg)
    db_builder.prepare_and_save_vectordb()

    print()
    print("=" * 60)
    print("All done! You can now run the chatbot:")
    print("  cd RAG-GPT-BusyInBrooklyn && python src/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
