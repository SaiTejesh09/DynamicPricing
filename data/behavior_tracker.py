import random
from datetime import datetime, timedelta
from typing import Dict, List
from data.database import SessionLocal, CustomerBehavior, Product
import numpy as np

class BehaviorSimulator:
    """Simulates customer behavior data for testing"""
    
    def __init__(self):
        self.db = SessionLocal()
    
    def generate_customer_behavior(self, product_id: int, days: int = 30) -> List[Dict]:
        """Generate realistic customer behavior data"""
        behaviors = []
        
        for day in range(days):
            date = datetime.now() - timedelta(days=day)
            
            # Simulate seasonal trends
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * day / 365)
            
            # Weekend effect
            weekend_boost = 1.2 if date.weekday() >= 5 else 1.0
            
            # Base metrics with realistic patterns
            base_views = random.randint(50, 200) * seasonal_factor * weekend_boost
            cart_conversion_rate = random.uniform(0.05, 0.15)  # 5-15% add to cart
            purchase_conversion_rate = random.uniform(0.02, 0.08)  # 2-8% purchase
            
            behavior = {
                "product_id": product_id,
                "page_views": int(base_views),
                "add_to_cart": int(base_views * cart_conversion_rate),
                "purchases": int(base_views * purchase_conversion_rate),
                "wishlist_adds": int(base_views * random.uniform(0.01, 0.03)),
                "session_duration": random.uniform(30, 300),  # 30 seconds to 5 minutes
                "timestamp": date
            }
            
            behaviors.append(behavior)
        
        return behaviors
    
    def calculate_demand_score(self, product_id: int, days: int = 7) -> float:
        """Calculate demand score based on recent behavior"""
        try:
            recent_behavior = self.db.query(CustomerBehavior).filter(
                CustomerBehavior.product_id == product_id,
                CustomerBehavior.timestamp >= datetime.now() - timedelta(days=days)
            ).all()
            
            if not recent_behavior:
                return 0.5  # Neutral demand
            
            total_views = sum(b.page_views for b in recent_behavior)
            total_carts = sum(b.add_to_cart for b in recent_behavior)
            total_purchases = sum(b.purchases for b in recent_behavior)
            
            if total_views == 0:
                return 0.5
            
            # Calculate engagement scores
            cart_rate = total_carts / total_views
            purchase_rate = total_purchases / total_views
            
            # Combine metrics for demand score (0-1 scale)
            demand_score = min(1.0, (cart_rate * 0.6 + purchase_rate * 0.4) * 10)
            
            return demand_score
            
        except Exception as e:
            print(f"Error calculating demand score: {e}")
            return 0.5
    
    def simulate_real_time_behavior(self, product_id: int) -> Dict:
        """Simulate real-time behavior updates"""
        current_hour = datetime.now().hour
        
        # Simulate hourly patterns (more activity during day)
        if 9 <= current_hour <= 21:  # Business hours
            activity_multiplier = random.uniform(1.2, 2.0)
        elif 21 <= current_hour <= 23:  # Evening
            activity_multiplier = random.uniform(0.8, 1.5)
        else:  # Night/early morning
            activity_multiplier = random.uniform(0.3, 0.8)
        
        base_activity = random.randint(5, 20) * activity_multiplier
        
        behavior = {
            "product_id": product_id,
            "page_views": int(base_activity),
            "add_to_cart": int(base_activity * random.uniform(0.05, 0.12)),
            "purchases": int(base_activity * random.uniform(0.02, 0.06)),
            "wishlist_adds": int(base_activity * random.uniform(0.01, 0.03)),
            "session_duration": random.uniform(45, 180),
            "timestamp": datetime.now()
        }
        
        return behavior
    
    def save_behavior_data(self, behaviors: List[Dict]):
        """Save behavior data to database"""
        try:
            for behavior in behaviors:
                customer_behavior = CustomerBehavior(**behavior)
                self.db.add(customer_behavior)
            self.db.commit()
            print(f"Saved {len(behaviors)} behavior records")
        except Exception as e:
            print(f"Error saving behavior data: {e}")
            self.db.rollback()
    
    def get_trending_products(self, limit: int = 10) -> List[Dict]:
        """Get products with highest demand scores"""
        try:
            products = self.db.query(Product).all()
            trending = []
            
            for product in products:
                demand_score = self.calculate_demand_score(product.id)
                trending.append({
                    "product_id": product.id,
                    "name": product.name,
                    "demand_score": demand_score,
                    "current_price": product.current_price
                })
            
            # Sort by demand score
            trending.sort(key=lambda x: x["demand_score"], reverse=True)
            return trending[:limit]
            
        except Exception as e:
            print(f"Error getting trending products: {e}")
            return []
    
    def close(self):
        self.db.close()

# Generate sample data
def generate_sample_behavior_data():
    simulator = BehaviorSimulator()
    
    try:
        # Get all products
        products = simulator.db.query(Product).all()
        
        for product in products:
            # Generate historical behavior
            behaviors = simulator.generate_customer_behavior(product.id, days=30)
            simulator.save_behavior_data(behaviors)
            
            # Generate recent real-time behavior
            recent_behavior = simulator.simulate_real_time_behavior(product.id)
            simulator.save_behavior_data([recent_behavior])
        
        print("Sample behavior data generated successfully")
        
    finally:
        simulator.close()

if __name__ == "__main__":
    generate_sample_behavior_data()
