"""
Web scraper for busyinbrooklyn.com.

Crawls the site via sitemap or category pagination to collect recipe content.
Respects rate limits with configurable delay between requests.
"""

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from utils.load_config import LoadConfig

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


class BusyInBrooklynScraper:
    """Scrapes recipe content from busyinbrooklyn.com."""

    def __init__(self, config: Optional[LoadConfig] = None):
        self.cfg = config or LoadConfig()
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.visited_urls: set = set()
        self.recipes: List[Dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scrape(self) -> List[Dict]:
        """Run the full scrape pipeline: discover URLs then fetch content."""
        urls = self._discover_urls()
        print(f"Discovered {len(urls)} unique page URLs to scrape.")

        for i, url in enumerate(urls):
            if i >= self.cfg.max_pages:
                print(f"Reached max_pages limit ({self.cfg.max_pages}). Stopping.")
                break
            self._scrape_page(url)
            if (i + 1) % 25 == 0:
                print(f"  ... scraped {i + 1}/{len(urls)} pages")
            time.sleep(self.cfg.delay_between_requests)

        print(f"Scraping complete. Collected {len(self.recipes)} pages of content.")
        return self.recipes

    def save(self, path: Optional[str] = None):
        """Persist scraped data to a JSON file."""
        out_path = path or self.cfg.scraped_data_path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.recipes, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(self.recipes)} pages to {out_path}")

    @staticmethod
    def load(path: str) -> List[Dict]:
        """Load previously scraped data from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # URL discovery
    # ------------------------------------------------------------------

    def _discover_urls(self) -> List[str]:
        """Try sitemap first, fall back to crawling category pages."""
        urls = self._try_sitemap()
        if urls:
            return urls
        print("Sitemap not accessible. Falling back to category-page crawling.")
        return self._crawl_category_pages()

    def _try_sitemap(self) -> List[str]:
        """Attempt to parse WordPress sitemap XML for post URLs."""
        urls: List[str] = []
        try:
            # Try the main sitemap index first
            resp = self.session.get(self.cfg.sitemap_url, timeout=15)
            if resp.status_code != 200:
                # Try common WordPress sitemap patterns
                for sitemap_path in [
                    "/wp-sitemap.xml",
                    "/sitemap.xml",
                    "/sitemap_index.xml",
                    "/post-sitemap.xml",
                ]:
                    alt_url = self.cfg.base_url + sitemap_path
                    resp = self.session.get(alt_url, timeout=15)
                    if resp.status_code == 200:
                        break
                else:
                    return []

            root = ET.fromstring(resp.content)
            # Handle sitemap index (contains links to sub-sitemaps)
            ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            sub_sitemaps = root.findall(".//sm:sitemap/sm:loc", ns)
            if sub_sitemaps:
                for sm in sub_sitemaps:
                    sub_url = sm.text.strip()
                    # Only fetch post sitemaps, skip category/tag sitemaps
                    if "post" in sub_url:
                        urls.extend(self._parse_sitemap(sub_url))
                        time.sleep(0.5)
            else:
                # Direct URL list
                for loc in root.findall(".//sm:url/sm:loc", ns):
                    url = loc.text.strip()
                    if self._is_recipe_url(url):
                        urls.append(url)

            print(f"Sitemap yielded {len(urls)} post URLs.")
        except Exception as e:
            print(f"Sitemap parsing failed: {e}")
            return []
        return list(dict.fromkeys(urls))  # deduplicate preserving order

    def _parse_sitemap(self, sitemap_url: str) -> List[str]:
        """Parse a single sitemap XML for URLs."""
        urls = []
        try:
            resp = self.session.get(sitemap_url, timeout=15)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
                for loc in root.findall(".//sm:url/sm:loc", ns):
                    url = loc.text.strip()
                    if self._is_recipe_url(url):
                        urls.append(url)
        except Exception as e:
            print(f"Error parsing sub-sitemap {sitemap_url}: {e}")
        return urls

    def _crawl_category_pages(self) -> List[str]:
        """Crawl paginated category pages to discover recipe URLs."""
        urls: List[str] = []
        for cat_url in self.cfg.category_urls:
            page_num = 1
            while True:
                page_url = cat_url if page_num == 1 else f"{cat_url}page/{page_num}/"
                try:
                    resp = self.session.get(page_url, timeout=15)
                    if resp.status_code != 200:
                        break
                    soup = BeautifulSoup(resp.text, "html.parser")
                    # Find article links - common WordPress patterns
                    links_found = 0
                    for a_tag in soup.select("article a[href], .entry-title a[href], h2 a[href]"):
                        href = a_tag.get("href", "")
                        if href and self._is_recipe_url(href):
                            if href not in urls:
                                urls.append(href)
                                links_found += 1
                    if links_found == 0:
                        break
                    page_num += 1
                    time.sleep(self.cfg.delay_between_requests)
                except Exception as e:
                    print(f"Error crawling {page_url}: {e}")
                    break

            print(f"  Category {cat_url.split('/')[-2]}: found links so far = {len(urls)}")
        return list(dict.fromkeys(urls))

    # ------------------------------------------------------------------
    # Page scraping
    # ------------------------------------------------------------------

    def _scrape_page(self, url: str):
        """Fetch a single page and extract structured recipe content."""
        if url in self.visited_urls:
            return
        self.visited_urls.add(url)

        try:
            resp = self.session.get(url, timeout=15)
            if resp.status_code != 200:
                return
        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return

        soup = BeautifulSoup(resp.text, "html.parser")

        title = self._extract_title(soup)
        content = self._extract_content(soup)
        recipe_card = self._extract_recipe_card(soup)
        categories = self._extract_categories(soup)

        if not content and not recipe_card:
            return

        # Combine all text for the page
        full_text_parts = []
        if title:
            full_text_parts.append(f"Title: {title}")
        if categories:
            full_text_parts.append(f"Categories: {', '.join(categories)}")
        if content:
            full_text_parts.append(content)
        if recipe_card:
            full_text_parts.append(recipe_card)

        full_text = "\n\n".join(full_text_parts)

        self.recipes.append(
            {
                "url": url,
                "title": title or "Untitled",
                "categories": categories,
                "content": full_text,
            }
        )

    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        tag = soup.find("h1", class_=re.compile(r"entry-title|post-title"))
        if not tag:
            tag = soup.find("h1")
        return tag.get_text(strip=True) if tag else None

    def _extract_content(self, soup: BeautifulSoup) -> str:
        """Extract main post body text."""
        # Try common WordPress content containers
        article = (
            soup.find("div", class_=re.compile(r"entry-content|post-content"))
            or soup.find("article")
        )
        if not article:
            return ""

        # Remove script, style, nav, aside, comments
        for unwanted in article.find_all(
            ["script", "style", "nav", "aside", "footer", "iframe", "ins"]
        ):
            unwanted.decompose()

        paragraphs = article.find_all(["p", "h2", "h3", "h4", "li"])
        text_parts = []
        for p in paragraphs:
            text = p.get_text(separator=" ", strip=True)
            if text and len(text) > 10:
                if p.name in ("h2", "h3", "h4"):
                    text = f"\n## {text}\n"
                text_parts.append(text)
        return "\n".join(text_parts)

    def _extract_recipe_card(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract structured recipe data from recipe card plugins (WPRM, Tasty, etc.)."""
        card = (
            soup.find("div", class_=re.compile(r"wprm-recipe|tasty-recipe|recipe-card"))
            or soup.find("div", {"id": re.compile(r"recipe")})
        )
        if not card:
            return None

        parts = []

        # Recipe name
        name_el = card.find(class_=re.compile(r"wprm-recipe-name|recipe-title|tasty-recipes-title"))
        if name_el:
            parts.append(f"Recipe: {name_el.get_text(strip=True)}")

        # Description / summary
        desc_el = card.find(class_=re.compile(r"wprm-recipe-summary|recipe-description"))
        if desc_el:
            parts.append(f"Description: {desc_el.get_text(strip=True)}")

        # Prep / Cook / Total time
        for time_cls in ["prep-time", "cook-time", "total-time"]:
            time_el = card.find(class_=re.compile(time_cls))
            if time_el:
                parts.append(time_el.get_text(separator=" ", strip=True))

        # Servings
        servings_el = card.find(class_=re.compile(r"servings|yield"))
        if servings_el:
            parts.append(f"Servings: {servings_el.get_text(strip=True)}")

        # Ingredients
        ingredients = card.find_all(
            class_=re.compile(r"wprm-recipe-ingredient|ingredient")
        )
        if ingredients:
            parts.append("\nIngredients:")
            for ing in ingredients:
                parts.append(f"- {ing.get_text(separator=' ', strip=True)}")

        # Instructions
        instructions = card.find_all(
            class_=re.compile(r"wprm-recipe-instruction|instruction|direction")
        )
        if instructions:
            parts.append("\nInstructions:")
            for i, inst in enumerate(instructions, 1):
                text = inst.get_text(separator=" ", strip=True)
                if text:
                    parts.append(f"{i}. {text}")

        # Notes
        notes_el = card.find(class_=re.compile(r"wprm-recipe-notes|recipe-notes"))
        if notes_el:
            parts.append(f"\nNotes: {notes_el.get_text(separator=' ', strip=True)}")

        return "\n".join(parts) if parts else None

    def _extract_categories(self, soup: BeautifulSoup) -> List[str]:
        cats = []
        cat_links = soup.select(".cat-links a, .entry-categories a, [rel='tag']")
        for a in cat_links:
            text = a.get_text(strip=True)
            if text:
                cats.append(text)
        return list(dict.fromkeys(cats))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_recipe_url(self, url: str) -> bool:
        """Filter out non-recipe URLs (tag pages, archives, media, etc.)."""
        if not url.startswith(self.cfg.base_url):
            return False
        skip_patterns = [
            "/tag/", "/page/", "/author/", "/wp-content/",
            "/wp-admin/", "/wp-json/", "/feed/", "/comments/",
            "/category/", "#", "?", ".jpg", ".png", ".gif", ".pdf",
        ]
        for pattern in skip_patterns:
            if pattern in url:
                return False
        return True
