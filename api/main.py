from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime
import asyncio

from data.database import get_db, Product, create_tables, SessionLocal
from data.scraper import ProductScraper
from data.behavior_tracker import BehaviorSimulator
from models.pricing_model import PricingModelTrainer
from config.settings import settings

app = FastAPI(title="Dynamic Pricing API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
pricing_model = PricingModelTrainer()
behavior_simulator = BehaviorSimulator()

# Pydantic models
class ProductCreate(BaseModel):
    name: str
    category: str
    base_price: float
    stock_quantity: int = 100

class ProductResponse(BaseModel):
    id: int
    name: str
    category: str
    base_price: float
    current_price: float
    stock_quantity: int
    updated_at: datetime

class PriceUpdate(BaseModel):
    product_id: int
    new_price: float
    reason: str

class PricingRequest(BaseModel):
    product_id: int

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database and load model"""
    create_tables()
    print("Database initialized")
    
    # Load or train model
    try:
        pricing_model.load_model('best_model.pth')
        print("Pricing model loaded successfully")
    except:
        print("No existing model found. Will train when needed.")

# API Endpoints
@app.get("/")
async def root():
    return {"message": "Dynamic Pricing System API", "version": "1.0.0"}

@app.post("/products/", response_model=ProductResponse)
async def create_product(product: ProductCreate, db = Depends(get_db)):
    """Create a new product"""
    db_product = Product(
        name=product.name,
        category=product.category,
        base_price=product.base_price,
        current_price=product.base_price,  # Start with base price
        stock_quantity=product.stock_quantity
    )
    db.add(db_product)
    db.commit()
    db.refresh(db_product)
    return db_product

@app.get("/products/", response_model=List[ProductResponse])
async def get_products(skip: int = 0, limit: int = 100, db = Depends(get_db)):
    """Get all products"""
    products = db.query(Product).offset(skip).limit(limit).all()
    return products

@app.get("/products/{product_id}", response_model=ProductResponse)
async def get_product(product_id: int, db = Depends(get_db)):
    """Get a specific product"""
    product = db.query(Product).filter(Product.id == product_id).first()
    if product is None:
        raise HTTPException(status_code=404, detail="Product not found")
    return product

@app.post("/predict-price/")
async def predict_optimal_price(request: PricingRequest, db = Depends(get_db)):
    """Predict optimal price for a product"""
    # Get product
    product = db.query(Product).filter(Product.id == request.product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    try:
        # Get price prediction
        price_multiplier = pricing_model.predict_price(request.product_id)
        suggested_price = product.base_price * price_multiplier
        
        # Calculate demand score
        demand_score = behavior_simulator.calculate_demand_score(request.product_id)
        
        return {
            "product_id": request.product_id,
            "current_price": product.current_price,
            "suggested_price": round(suggested_price, 2),
            "price_multiplier": round(price_multiplier, 3),
            "demand_score": round(demand_score, 3),
            "recommendation": "increase" if suggested_price > product.current_price else "decrease",
            "timestamp": datetime.now()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/update-price/")
async def update_product_price(update: PriceUpdate, db = Depends(get_db)):
    """Update product price"""
    product = db.query(Product).filter(Product.id == update.product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    old_price = product.current_price
    product.current_price = update.new_price
    product.updated_at = datetime.now()
    
    db.commit()
    
    return {
        "product_id": update.product_id,
        "old_price": old_price,
        "new_price": update.new_price,
        "change_percent": round(((update.new_price - old_price) / old_price) * 100, 2),
        "reason": update.reason,
        "updated_at": product.updated_at
    }

@app.get("/analytics/trending")
async def get_trending_products():
    """Get trending products based on demand"""
    try:
        trending = behavior_simulator.get_trending_products(limit=10)
        return {"trending_products": trending}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analytics failed: {str(e)}")

@app.post("/simulate-behavior/")
async def simulate_customer_behavior(product_id: int):
    """Simulate customer behavior for testing"""
    try:
        # Generate behavior data
        behaviors = behavior_simulator.generate_customer_behavior(product_id, days=7)
        behavior_simulator.save_behavior_data(behaviors)
        
        return {
            "message": f"Generated {len(behaviors)} behavior records for product {product_id}",
            "product_id": product_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")

@app.post("/scrape-prices/")
async def scrape_competitor_prices():
    """Trigger price scraping"""
    try:
        scraper = ProductScraper()
        
        # Sample products to scrape
        products_to_scrape = ["laptop", "smartphone", "headphones"]
        
        results = await scraper.scrape_multiple_sources(products_to_scrape)
        scraper.save_scraped_data(results)
        scraper.close()
        
        return {
            "message": f"Scraped {len(results)} price records",
            "products_scraped": len(products_to_scrape)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scraping failed: {str(e)}")

@app.post("/train-model/")
async def retrain_pricing_model():
    """Retrain the pricing model"""
    try:
        train_loader, val_loader = pricing_model.prepare_data()
        train_losses, val_losses = pricing_model.train_model(train_loader, val_loader, epochs=50)
        
        # Evaluate
        metrics = pricing_model.evaluate_model(val_loader)
        
        return {
            "message": "Model retrained successfully",
            "final_train_loss": train_losses[-1] if train_losses else 0,
            "final_val_loss": val_losses[-1] if val_losses else 0,
            "r2_score": metrics.get('r2', 0)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "model_loaded": pricing_model.model is not None
    }

if __name__ == "__main__":
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)
