import matplotlib.pyplot as plt
import pandas as pd

def generate_chart_image(stock_data: list, save_path: str) -> str:
    """Generates and saves a stock chart image, returning the file path."""
    df = pd.DataFrame(stock_data)
    # Assuming the 'time' key might not be a datetime object yet
    df['time'] = pd.to_datetime(df['time'])

    plt.figure(figsize=(6, 3))
    plt.plot(df['time'], df['price'], color='blue', linewidth=2.5)
    plt.axis('off') # Hides axes for a cleaner look for the AI
    plt.tight_layout()
    plt.savefig(save_path, format='png', bbox_inches='tight', pad_inches=0)
    plt.close() # Close the plot to free up memory

    print(f"📊 Chart saved to: {save_path}")
    return save_path