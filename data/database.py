from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from config.settings import settings

Base = declarative_base()
engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Product(Base):
    __tablename__ = "products"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    category = Column(String)
    base_price = Column(Float)
    current_price = Column(Float)
    competitor_avg_price = Column(Float)
    stock_quantity = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)

class PriceHistory(Base):
    __tablename__ = "price_history"
    
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(Integer)
    price = Column(Float)
    competitor_price = Column(Float)
    demand_score = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

class CustomerBehavior(Base):
    __tablename__ = "customer_behavior"
    
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(Integer)
    page_views = Column(Integer, default=0)
    add_to_cart = Column(Integer, default=0)
    purchases = Column(Integer, default=0)
    wishlist_adds = Column(Integer, default=0)
    session_duration = Column(Float, default=0.0)
    timestamp = Column(DateTime, default=datetime.utcnow)

class CompetitorPrice(Base):
    __tablename__ = "competitor_prices"
    
    id = Column(Integer, primary_key=True, index=True)
    product_name = Column(String)
    competitor_name = Column(String)
    price = Column(Float)
    url = Column(String)
    in_stock = Column(Boolean, default=True)
    scraped_at = Column(DateTime, default=datetime.utcnow)

def create_tables():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
