import os
from typing import List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "sqlite:///./pricing_system.db"
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # Scraping Settings
    SCRAPING_DELAY: float = 2.0
    MAX_CONCURRENT_REQUESTS: int = 5
    USER_AGENTS: List[str] = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
    ]
    
    # Model Settings
    MODEL_SAVE_PATH: str = "./models/saved_models/"
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.001
    EPOCHS: int = 100
    
    # Pricing Settings
    MIN_PRICE_MULTIPLIER: float = 0.7
    MAX_PRICE_MULTIPLIER: float = 1.5
    BASE_PROFIT_MARGIN: float = 0.3
    
    class Config:
        env_file = ".env"

settings = Settings()
