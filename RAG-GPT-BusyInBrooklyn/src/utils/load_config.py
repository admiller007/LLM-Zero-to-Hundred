import os
import shutil
import yaml
from dotenv import load_dotenv
from pyprojroot import here

load_dotenv()


class LoadConfig:
    def __init__(self) -> None:
        with open(here("configs/app_config.yml")) as cfg:
            app_config = yaml.load(cfg, Loader=yaml.FullLoader)

        # Scraper configs
        scraper = app_config["scraper_config"]
        self.base_url = scraper["base_url"]
        self.sitemap_url = scraper["sitemap_url"]
        self.category_urls = scraper["category_urls"]
        self.max_pages = scraper["max_pages"]
        self.delay_between_requests = scraper["delay_between_requests"]
        self.scraped_data_path = str(here(scraper["scraped_data_path"]))

        # Directories
        self.persist_directory = str(
            here(app_config["directories"]["persist_directory"])
        )

        # Embedding (local HuggingFace model - no API key needed)
        self.embedding_model = app_config["embedding_model_config"]["model"]

        # LLM (DeepSeek)
        llm = app_config["llm_config"]
        self.llm_model = llm["model"]
        self.llm_base_url = llm["base_url"]
        self.llm_system_role = llm["llm_system_role"]
        self.temperature = llm["temperature"]
        self.max_tokens = llm["max_tokens"]

        # Splitter
        self.chunk_size = app_config["splitter_config"]["chunk_size"]
        self.chunk_overlap = app_config["splitter_config"]["chunk_overlap"]

        # Retrieval
        self.k = app_config["retrieval_config"]["k"]

        # Memory
        self.number_of_q_a_pairs = app_config["memory"]["number_of_q_a_pairs"]

        # Validate DeepSeek API key
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.deepseek_api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY not found. Set it in your .env file or environment. "
                "Get a key at https://platform.deepseek.com/api_keys"
            )

    def create_directory(self, directory_path: str):
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)

    def remove_directory(self, directory_path: str):
        if os.path.exists(directory_path):
            try:
                shutil.rmtree(directory_path)
                print(f"Removed directory: {directory_path}")
            except OSError as e:
                print(f"Error removing directory: {e}")
