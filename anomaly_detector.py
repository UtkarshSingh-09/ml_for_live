import pandas as pd

def is_movement_significant(stock_data: list, threshold: float = 2.0) -> (bool, float):
    """
    Checks for significant price movement.
    Returns a tuple: (is_significant, percent_change)
    """
    if len(stock_data) < 2:
        return (False, 0.0)
    
    df = pd.DataFrame(stock_data)
    latest_price = df['price'].iloc[-1]
    start_price = df['price'].iloc[0]
    
    percent_change = ((latest_price - start_price) / start_price) * 100
    
    if abs(percent_change) >= threshold:
        return (True, percent_change)
    else:
        return (False, percent_change)