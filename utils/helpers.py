import random
import string
from datetime import datetime, timedelta
from typing import List, Dict
import numpy as np

def generate_random_string(length: int = 8) -> str:
    """Generate a random string"""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

def generate_sample_products() -> List[Dict]:
    """Generate sample products for testing"""
    categories = ['Electronics', 'Clothing', 'Books', 'Home & Garden', 'Sports']
    
    product_names = {
        'Electronics': ['Laptop', 'Smartphone', 'Headphones', 'Tablet', 'Smart Watch'],
        'Clothing': ['T-Shirt', 'Jeans', 'Sneakers', 'Jacket', 'Dress'],
        'Books': ['Python Programming', 'Machine Learning Guide', 'Data Science Handbook', 'AI Ethics', 'Deep Learning'],
        'Home & Garden': ['Coffee Maker', 'Plant Pot', 'LED Bulb', 'Garden Tools', 'Kitchen Scale'],
        'Sports': ['Running Shoes', 'Yoga Mat', 'Dumbbells', 'Water Bottle', 'Fitness Tracker']
    }
    
    products = []
    for category in categories:
        for name in product_names[category]:
            base_price = random.uniform(20, 500)
            products.append({
                'name': f"{name} - {generate_random_string(4)}",
                'category': category,
                'base_price': round(base_price, 2),
                'stock_quantity': random.randint(10, 200)
            })
    
    return products

def calculate_price_elasticity(price_changes: List[float], demand_changes: List[float]) -> float:
    """Calculate price elasticity of demand"""
    if len(price_changes) != len(demand_changes) or len(price_changes) < 2:
        return -1.0  # Default elasticity
    
    try:
        # Calculate percentage changes
        price_pct_changes = [(p - price_changes[0]) / price_changes[0] for p in price_changes[1:]]
        demand_pct_changes = [(d - demand_changes[0]) / demand_changes[0] for d in demand_changes[1:]]
        
        # Calculate elasticity as average ratio
        elasticities = [d_change / p_change if p_change != 0 else 0 
                       for p_change, d_change in zip(price_pct_changes, demand_pct_changes)]
        
        return np.mean(elasticities) if elasticities else -1.0
    
    except Exception:
        return -1.0

def get_seasonal_multiplier(date: datetime = None) -> float:
    """Get seasonal multiplier based on date"""
    if date is None:
        date = datetime.now()
    
    month = date.month
    
    # Holiday seasons (Nov, Dec, Jan)
    if month in [11, 12, 1]:
        return 1.3  # 30% increase during holidays
    
    # Summer season (Jun, Jul, Aug)
    elif month in [6, 7, 8]:
        return 1.1  # 10% increase in summer
    
    # Back to school (Sep)
    elif month == 9:
        return 1.2  # 20% increase for back-to-school
    
    # Regular seasons
    else:
        return 1.0

def format_currency(amount: float, currency: str = 'USD') -> str:
    """Format currency for display"""
    symbol = {'USD': '$', 'EUR': '€', 'GBP': '£'}.get(currency, '$')
    return f"{symbol}{amount:.2f}"

def calculate_profit_margin(selling_price: float, cost_price: float) -> float:
    """Calculate profit margin percentage"""
    if selling_price <= 0:
        return 0.0
    
    profit = selling_price - cost_price
    return (profit / selling_price) * 100

def get_competitor_price_position(our_price: float, competitor_prices: List[float]) -> Dict:
    """Determine price position relative to competitors"""
    if not competitor_prices:
        return {'position': 'unknown', 'percentile': 0.5}
    
    competitor_prices = [p for p in competitor_prices if p > 0]  # Filter valid prices
    if not competitor_prices:
        return {'position': 'unknown', 'percentile': 0.5}
    
    # Sort prices
    sorted_prices = sorted(competitor_prices)
    
    # Find position
    position_index = sum(1 for price in sorted_prices if price < our_price)
    percentile = position_index / len(sorted_prices)
    
    # Determine position category
    if percentile < 0.25:
        position = 'low'
    elif percentile < 0.75:
        position = 'middle'
    else:
        position = 'high'
    
    return {
        'position': position,
        'percentile': percentile,
        'cheaper_than': position_index,
        'total_competitors': len(sorted_prices),
        'min_competitor_price': min(sorted_prices),
        'max_competitor_price': max(sorted_prices),
        'avg_competitor_price': np.mean(sorted_prices)
    }

def validate_price_change(old_price: float, new_price: float, max_change_percent: float = 20.0) -> Dict:
    """Validate if price change is reasonable"""
    if old_price <= 0:
        return {'valid': False, 'reason': 'Invalid old price'}
    
    if new_price <= 0:
        return {'valid': False, 'reason': 'Invalid new price'}
    
    change_percent = abs((new_price - old_price) / old_price) * 100
    
    if change_percent > max_change_percent:
        return {
            'valid': False, 
            'reason': f'Price change too large: {change_percent:.1f}% > {max_change_percent}%'
        }
    
    return {
        'valid': True,
        'change_percent': change_percent,
        'direction': 'increase' if new_price > old_price else 'decrease'
    }

# Time-based utilities
def get_time_of_day_multiplier(hour: int = None) -> float:
    """Get demand multiplier based on time of day"""
    if hour is None:
        hour = datetime.now().hour
    
    # Peak hours (9 AM - 9 PM)
    if 9 <= hour <= 21:
        return 1.2
    
    # Evening hours (21 - 23)
    elif 21 <= hour <= 23:
        return 1.1
    
    # Night/early morning (0 - 9)
    else:
        return 0.8

def is_business_day(date: datetime = None) -> bool:
    """Check if date is a business day"""
    if date is None:
        date = datetime.now()
    
    return date.weekday() < 5  # Monday = 0, Sunday = 6

def get_next_price_update_time() -> datetime:
    """Get the next scheduled price update time"""
    now = datetime.now()
    
    # Schedule updates every 4 hours during business hours
    business_hours = [9, 13, 17, 21]
    
    for hour in business_hours:
        update_time = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if update_time > now:
            return update_time
    
    # If no more updates today, schedule for tomorrow 9 AM
    tomorrow = now + timedelta(days=1)
    return tomorrow.replace(hour=9, minute=0, second=0, microsecond=0)
