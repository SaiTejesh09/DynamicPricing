#!/usr/bin/env python3
"""
Main runner script for the Dynamic Pricing System
"""

import asyncio
import sys
import os
from datetime import datetime

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.database import create_tables, SessionLocal, Product
from data.scraper import ProductScraper
from data.behavior_tracker import BehaviorSimulator, generate_sample_behavior_data
from models.pricing_model import PricingModelTrainer
from api.main import app
from utils.helpers import generate_sample_products
import uvicorn
from config.settings import settings

def setup_database():
    """Initialize database with sample data"""
    print("Setting up database...")
    create_tables()
    
    # Check if we already have products
    db = SessionLocal()
    try:
        existing_products = db.query(Product).count()
        if existing_products > 0:
            print(f"Database already contains {existing_products} products")
            return
        
        # Generate sample products
        sample_products = generate_sample_products()
        
        for product_data in sample_products:
            product = Product(
                name=product_data['name'],
                category=product_data['category'],
                base_price=product_data['base_price'],
                current_price=product_data['base_price'],
                stock_quantity=product_data['stock_quantity']
            )
            db.add(product)
        
        db.commit()
        print(f"Created {len(sample_products)} sample products")
        
    except Exception as e:
        print(f"Error setting up database: {e}")
        db.rollback()
    finally:
        db.close()

async def run_initial_data_collection():
    """Run initial data collection"""
    print("Running initial data collection...")
    
    try:
        # Generate sample behavior data
        print("Generating customer behavior data...")
        generate_sample_behavior_data()
        
        # Run price scraping
        print("Scraping competitor prices...")
        scraper = ProductScraper()
        try:
            products_to_scrape = ["laptop", "smartphone", "headphones", "tablet"]
            results = await scraper.scrape_multiple_sources(products_to_scrape)
            scraper.save_scraped_data(results)
            print(f"Scraped {len(results)} competitor prices")
        finally:
            scraper.close()
        
    except Exception as e:
        print(f"Error during data collection: {e}")

def train_initial_model():
    """Train the initial pricing model"""
    print("Training initial pricing model...")
    
    trainer = PricingModelTrainer()
    try:
        # Prepare data and train
        train_loader, val_loader = trainer.prepare_data()
        train_losses, val_losses = trainer.train_model(train_loader, val_loader, epochs=50)
        
        # Evaluate
        metrics = trainer.evaluate_model(val_loader)
        print("Model Training Complete!")
        print(f"Final RMSE: {metrics['rmse']:.4f}")
        print(f"R² Score: {metrics['r2']:.4f}")
        
    except Exception as e:
        print(f"Model training failed: {e}")
        print("The API will work with a default model")
    finally:
        trainer.close()

def run_api_server():
    """Run the FastAPI server"""
    print(f"Starting API server on {settings.API_HOST}:{settings.API_PORT}")
    print(f"API Documentation available at: http://{settings.API_HOST}:{settings.API_PORT}/docs")
    
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True
    )

async def main():
    """Main function"""
    print("=" * 50)
    print("Dynamic Pricing System - Setup and Launch")
    print("=" * 50)
    
    # Step 1: Setup database
    setup_database()
    
    # Step 2: Collect initial data
    await run_initial_data_collection()
    
    # Step 3: Train initial model
    train_initial_model()
    
    # Step 4: Launch API server
    print("\nSetup complete! Launching API server...")
    run_api_server()

def quick_demo():
    """Run a quick demonstration of the pricing system"""
    print("Running Quick Demo...")
    
    # Initialize components
    db = SessionLocal()
    trainer = PricingModelTrainer()
    behavior_sim = BehaviorSimulator()
    
    try:
        # Get a sample product
        product = db.query(Product).first()
        if not product:
            print("No products found. Please run full setup first.")
            return
        
        print(f"\nDemo Product: {product.name}")
        print(f"Base Price: ${product.base_price:.2f}")
        print(f"Current Price: ${product.current_price:.2f}")
        
        # Calculate demand score
        demand_score = behavior_sim.calculate_demand_score(product.id)
        print(f"Current Demand Score: {demand_score:.3f}")
        
        # Try price prediction
        try:
            price_multiplier = trainer.predict_price(product.id)
            suggested_price = product.base_price * price_multiplier
            
            print(f"\nAI Recommendations:")
            print(f"Price Multiplier: {price_multiplier:.3f}")
            print(f"Suggested Price: ${suggested_price:.2f}")
            
            if suggested_price > product.current_price:
                print("Recommendation: INCREASE price (high demand detected)")
            elif suggested_price < product.current_price:
                print("Recommendation: DECREASE price (low demand detected)")
            else:
                print("Recommendation: MAINTAIN current price")
                
        except Exception as e:
            print(f"Prediction failed: {e}")
            print("Try training the model first with: python run.py --train")
    
    finally:
        db.close()
        trainer.close()
        behavior_sim.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "--demo":
            quick_demo()
        elif sys.argv[1] == "--train":
            train_initial_model()
        elif sys.argv[1] == "--setup":
            asyncio.run(main())
        else:
            print("Available options:")
            print("  --setup   : Full setup (database, data collection, training)")
            print("  --demo    : Quick demo of pricing predictions")
            print("  --train   : Train model only")
            print("  (no args): Launch API server directly")
    else:
        # Default: just run the API server
        run_api_server()
