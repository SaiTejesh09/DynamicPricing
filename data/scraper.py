import asyncio
import aiohttp
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
import time
import random
from typing import List, Dict
from config.settings import settings
from data.database import SessionLocal, CompetitorPrice
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProductScraper:
    def __init__(self):
        self.session = requests.Session()
        self.setup_selenium()
    
    def setup_selenium(self):
        """Setup Selenium WebDriver"""
        options = Options()
        options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument(f'--user-agent={random.choice(settings.USER_AGENTS)}')
        
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=options)
    
    def scrape_amazon_price(self, product_url: str) -> Dict:
        """Scrape product price from Amazon"""
        try:
            self.driver.get(product_url)
            time.sleep(2)
            
            # Try different price selectors
            price_selectors = [
                '.a-price-whole',
                '.a-offscreen',
                '#price_inside_buybox',
                '.a-price .a-offscreen'
            ]
            
            product_name = ""
            price = 0.0
            
            try:
                name_element = self.driver.find_element(By.ID, "productTitle")
                product_name = name_element.text.strip()
            except:
                product_name = "Unknown Product"
            
            for selector in price_selectors:
                try:
                    price_element = self.driver.find_element(By.CSS_SELECTOR, selector)
                    price_text = price_element.text.replace(',', '').replace('$', '')
                    price = float(price_text)
                    break
                except:
                    continue
            
            return {
                "name": product_name,
                "price": price,
                "competitor": "Amazon",
                "url": product_url,
                "in_stock": True
            }
        
        except Exception as e:
            logger.error(f"Error scraping Amazon: {e}")
            return None
    
    def scrape_ebay_price(self, search_term: str) -> List[Dict]:
        """Scrape eBay prices for a product"""
        try:
            search_url = f"https://www.ebay.com/sch/i.html?_nkw={search_term.replace(' ', '+')}"
            self.driver.get(search_url)
            time.sleep(2)
            
            products = []
            
            # Find product listings
            listings = self.driver.find_elements(By.CSS_SELECTOR, '.s-item')[:5]  # Get first 5 results
            
            for listing in listings:
                try:
                    name_element = listing.find_element(By.CSS_SELECTOR, '.s-item__title')
                    price_element = listing.find_element(By.CSS_SELECTOR, '.s-item__price')
                    
                    name = name_element.text.strip()
                    price_text = price_element.text.replace('$', '').replace(',', '').split()[0]
                    price = float(price_text)
                    
                    products.append({
                        "name": name,
                        "price": price,
                        "competitor": "eBay",
                        "url": search_url,
                        "in_stock": True
                    })
                
                except Exception as e:
                    continue
            
            return products
        
        except Exception as e:
            logger.error(f"Error scraping eBay: {e}")
            return []
    
    async def scrape_multiple_sources(self, products: List[str]) -> List[Dict]:
        """Scrape multiple sources asynchronously"""
        all_results = []
        
        for product in products:
            # Scrape eBay
            ebay_results = self.scrape_ebay_price(product)
            all_results.extend(ebay_results)
            
            # Add delay to avoid being blocked
            await asyncio.sleep(settings.SCRAPING_DELAY)
        
        return all_results
    
    def save_scraped_data(self, scraped_data: List[Dict]):
        """Save scraped data to database"""
        db = SessionLocal()
        try:
            for item in scraped_data:
                if item:  # Skip None results
                    competitor_price = CompetitorPrice(
                        product_name=item["name"],
                        competitor_name=item["competitor"],
                        price=item["price"],
                        url=item["url"],
                        in_stock=item["in_stock"]
                    )
                    db.add(competitor_price)
            db.commit()
            logger.info(f"Saved {len(scraped_data)} price records")
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            db.rollback()
        finally:
            db.close()
    
    def close(self):
        """Close the WebDriver"""
        self.driver.quit()

# Example usage and testing
async def run_scraper_test():
    scraper = ProductScraper()
    
    test_products = [
        "laptop",
        "smartphone", 
        "headphones",
        "mouse",
        "keyboard"
    ]
    
    try:
        results = await scraper.scrape_multiple_sources(test_products)
        scraper.save_scraped_data(results)
        print(f"Scraped {len(results)} products successfully")
    finally:
        scraper.close()

if __name__ == "__main__":
    asyncio.run(run_scraper_test())
