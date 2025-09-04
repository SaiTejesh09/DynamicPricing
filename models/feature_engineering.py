import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Dict, List, Tuple
from data.database import SessionLocal, Product, PriceHistory, CustomerBehavior, CompetitorPrice

class FeatureEngineer:
    def __init__(self):
        self.db = SessionLocal()
        self.scaler = StandardScaler()
        
    def extract_time_features(self, timestamp: datetime) -> Dict:
        """Extract time-based features"""
        return {
            'hour': timestamp.hour,
            'day_of_week': timestamp.weekday(),
            'day_of_month': timestamp.day,
            'month': timestamp.month,
            'quarter': (timestamp.month - 1) // 3 + 1,
            'is_weekend': 1 if timestamp.weekday() >= 5 else 0,
            'is_holiday_season': 1 if timestamp.month in [11, 12, 1] else 0,
            'is_summer': 1 if timestamp.month in [6, 7, 8] else 0
        }
    
    def calculate_demand_features(self, product_id: int, days: int = 7) -> Dict:
        """Calculate demand-based features"""
        try:
            recent_behavior = self.db.query(CustomerBehavior).filter(
                CustomerBehavior.product_id == product_id,
                CustomerBehavior.timestamp >= datetime.now() - timedelta(days=days)
            ).all()
            
            if not recent_behavior:
                return {
                    'view_velocity': 0.0,
                    'cart_conversion_rate': 0.0,
                    'purchase_conversion_rate': 0.0,
                    'engagement_score': 0.0,
                    'demand_trend': 0.0
                }
            
            total_views = sum(b.page_views for b in recent_behavior)
            total_carts = sum(b.add_to_cart for b in recent_behavior)
            total_purchases = sum(b.purchases for b in recent_behavior)
            avg_session_duration = np.mean([b.session_duration for b in recent_behavior])
            
            # Calculate rates
            cart_rate = total_carts / max(total_views, 1)
            purchase_rate = total_purchases / max(total_views, 1)
            
            # Calculate trend (comparing first half vs second half of period)
            mid_point = len(recent_behavior) // 2
            if mid_point > 0:
                first_half_views = sum(b.page_views for b in recent_behavior[:mid_point])
                second_half_views = sum(b.page_views for b in recent_behavior[mid_point:])
                demand_trend = (second_half_views - first_half_views) / max(first_half_views, 1)
            else:
                demand_trend = 0.0
            
            return {
                'view_velocity': total_views / days,
                'cart_conversion_rate': cart_rate,
                'purchase_conversion_rate': purchase_rate,
                'engagement_score': (cart_rate * 0.4 + purchase_rate * 0.6) * avg_session_duration / 100,
                'demand_trend': demand_trend
            }
            
        except Exception as e:
            print(f"Error calculating demand features: {e}")
            return {
                'view_velocity': 0.0,
                'cart_conversion_rate': 0.0,
                'purchase_conversion_rate': 0.0,
                'engagement_score': 0.0,
                'demand_trend': 0.0
            }
    
    def calculate_competitor_features(self, product_name: str, days: int = 7) -> Dict:
        """Calculate competitor-based features"""
        try:
            recent_prices = self.db.query(CompetitorPrice).filter(
                CompetitorPrice.product_name.contains(product_name.split()[0]),  # Match by first word
                CompetitorPrice.scraped_at >= datetime.now() - timedelta(days=days)
            ).all()
            
            if not recent_prices:
                return {
                    'competitor_avg_price': 0.0,
                    'competitor_min_price': 0.0,
                    'competitor_max_price': 0.0,
                    'price_position': 0.5,
                    'competitor_count': 0
                }
            
            prices = [p.price for p in recent_prices if p.price > 0]
            
            if not prices:
                return {
                    'competitor_avg_price': 0.0,
                    'competitor_min_price': 0.0,
                    'competitor_max_price': 0.0,
                    'price_position': 0.5,
                    'competitor_count': 0
                }
            
            return {
                'competitor_avg_price': np.mean(prices),
                'competitor_min_price': min(prices),
                'competitor_max_price': max(prices),
                'price_position': 0.5,  # Will be calculated relative to our price
                'competitor_count': len(set(p.competitor_name for p in recent_prices))
            }
            
        except Exception as e:
            print(f"Error calculating competitor features: {e}")
            return {
                'competitor_avg_price': 0.0,
                'competitor_min_price': 0.0,
                'competitor_max_price': 0.0,
                'price_position': 0.5,
                'competitor_count': 0
            }
    
    def calculate_price_features(self, product_id: int, days: int = 30) -> Dict:
        """Calculate price history features"""
        try:
            price_history = self.db.query(PriceHistory).filter(
                PriceHistory.product_id == product_id,
                PriceHistory.timestamp >= datetime.now() - timedelta(days=days)
            ).order_by(PriceHistory.timestamp).all()
            
            if len(price_history) < 2:
                return {
                    'price_volatility': 0.0,
                    'price_trend': 0.0,
                    'days_since_last_change': 0,
                    'avg_price_30d': 0.0
                }
            
            prices = [p.price for p in price_history]
            
            # Calculate volatility (standard deviation of price changes)
            price_changes = [prices[i] - prices[i-1] for i in range(1, len(prices))]
            price_volatility = np.std(price_changes) if price_changes else 0.0
            
            # Calculate trend (linear regression slope)
            x = np.arange(len(prices))
            if len(prices) > 1:
                price_trend = np.polyfit(x, prices, 1)[0]  # slope
            else:
                price_trend = 0.0
            
            # Days since last price change
            current_price = prices[-1]
            days_since_change = 0
            for i in range(len(prices) - 2, -1, -1):
                if prices[i] != current_price:
                    break
                days_since_change += 1
            
            return {
                'price_volatility': price_volatility,
                'price_trend': price_trend,
                'days_since_last_change': days_since_change,
                'avg_price_30d': np.mean(prices)
            }
            
        except Exception as e:
            print(f"Error calculating price features: {e}")
            return {
                'price_volatility': 0.0,
                'price_trend': 0.0,
                'days_since_last_change': 0,
                'avg_price_30d': 0.0
            }
    
    def create_feature_vector(self, product_id: int) -> np.ndarray:
        """Create complete feature vector for a product"""
        try:
            # Get product info
            product = self.db.query(Product).filter(Product.id == product_id).first()
            if not product:
                return np.zeros(25)  # Return zero vector if product not found
            
            # Extract all feature groups
            time_features = self.extract_time_features(datetime.now())
            demand_features = self.calculate_demand_features(product_id)
            competitor_features = self.calculate_competitor_features(product.name)
            price_features = self.calculate_price_features(product_id)
            
            # Update price position relative to competitors
            if competitor_features['competitor_avg_price'] > 0:
                competitor_features['price_position'] = product.current_price / competitor_features['competitor_avg_price']
            
            # Combine all features
            features = []
            
            # Time features (8 features)
            features.extend([
                time_features['hour'] / 24,  # Normalize
                time_features['day_of_week'] / 6,
                time_features['day_of_month'] / 31,
                time_features['month'] / 12,
                time_features['quarter'] / 4,
                time_features['is_weekend'],
                time_features['is_holiday_season'],
                time_features['is_summer']
            ])
            
            # Demand features (5 features)
            features.extend([
                demand_features['view_velocity'] / 100,  # Normalize
                demand_features['cart_conversion_rate'],
                demand_features['purchase_conversion_rate'],
                demand_features['engagement_score'],
                demand_features['demand_trend']
            ])
            
            # Competitor features (5 features)
            features.extend([
                competitor_features['competitor_avg_price'] / max(product.current_price, 1),  # Normalize
                competitor_features['competitor_min_price'] / max(product.current_price, 1),
                competitor_features['competitor_max_price'] / max(product.current_price, 1),
                min(competitor_features['price_position'], 3.0) / 3.0,  # Cap at 3x and normalize
                competitor_features['competitor_count'] / 10  # Normalize assuming max 10 competitors
            ])
            
            # Price features (4 features)
            features.extend([
                price_features['price_volatility'] / max(product.current_price, 1),
                price_features['price_trend'] / max(product.current_price, 1),
                min(price_features['days_since_last_change'], 30) / 30,  # Cap at 30 days
                price_features['avg_price_30d'] / max(product.current_price, 1)
            ])
            
            # Product-specific features (3 features)
            features.extend([
                product.stock_quantity / 1000,  # Normalize assuming max 1000 stock
                product.current_price / product.base_price if product.base_price > 0 else 1.0,
                len(product.name) / 50  # Product name length as complexity indicator
            ])
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            print(f"Error creating feature vector: {e}")
            return np.zeros(25)
    
    def create_training_dataset(self, days: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        """Create training dataset with features and targets"""
        try:
            # Get all products
            products = self.db.query(Product).all()
            
            X = []  # Features
            y = []  # Target (optimal price multiplier)
            
            for product in products:
                # Create feature vector
                features = self.create_feature_vector(product.id)
                
                # Calculate target (simplified - based on demand score)
                demand_features = self.calculate_demand_features(product.id)
                
                # Target price multiplier based on demand
                base_multiplier = 1.0
                demand_adjustment = (demand_features['engagement_score'] - 0.5) * 0.3
                target_multiplier = np.clip(base_multiplier + demand_adjustment, 0.7, 1.5)
                
                X.append(features)
                y.append(target_multiplier)
            
            return np.array(X), np.array(y)
            
        except Exception as e:
            print(f"Error creating training dataset: {e}")
            return np.array([]), np.array([])
    
    def close(self):
        self.db.close()

# Test feature engineering
if __name__ == "__main__":
    fe = FeatureEngineer()
    try:
        X, y = fe.create_training_dataset()
        print(f"Created dataset with {X.shape[0]} samples and {X.shape[1]} features")
        print(f"Feature shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        if len(X) > 0:
            print(f"Sample features: {X[0]}")
            print(f"Sample target: {y[0]}")
    finally:
        fe.close()
