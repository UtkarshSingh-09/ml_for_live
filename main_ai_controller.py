import os
import json
import requests
import time
import asyncio
from datetime import datetime, timezone
from sentence_transformers import SentenceTransformer
import pandas as pd
import matplotlib.pyplot as plt
import faiss
import numpy as np
import yfinance as yf
from dotenv import load_dotenv

# --- FastAPI and Pydantic Imports ---
from fastapi import FastAPI, WebSocket
from pydantic import BaseModel

# --- Your existing code (unmodified) ---

def is_movement_significant(stock_data: list, threshold: float = 2.0) -> tuple[bool, float]:
    if not stock_data or len(stock_data) < 2:
        return False, 0.0
    start_price = stock_data[0]['price']
    end_price = stock_data[-1]['price']
    if start_price == 0:
        return False, 0.0
    percent_change = ((end_price - start_price) / start_price) * 100
    return abs(percent_change) >= threshold, percent_change

def get_market_narrative(chart_image_path: str, time_series_data: dict, retrieved_headlines: list) -> str:
    stock_symbol = time_series_data.get("ticker", "N/A")
    data = time_series_data.get("data", [])
    if not data:
        return f"Insufficient data to generate a narrative for {stock_symbol}."
        
    last_price = data[-1]['price']
    percent_change = is_movement_significant(data)[1]
    movement = "increased" if percent_change > 0 else "decreased"
    
    headlines_str = "; ".join(retrieved_headlines)
    narrative = (
        f"The stock for {stock_symbol} has {movement} by {percent_change:.2f}%, closing at approximately ${last_price:.2f}. "
        f"This price action may be influenced by recent news, with key headlines including: '{headlines_str}'. "
        f"The market appears to be reacting to these developments, suggesting a potential trend."
    )
    return narrative

# --- FIXED Encoder class ---
class MyEncoder:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def __call__(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()

def generate_chart_image(stock_data: list, save_path: str) -> str:
    df = pd.DataFrame(stock_data)
    df['time'] = pd.to_datetime(df['time'])
    plt.figure(figsize=(6, 3))
    plt.plot(df['time'], df['price'], color='blue', linewidth=2.5)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"📊 Chart saved to: {save_path}")
    return save_path

def get_live_stock_data(stock_symbol: str) -> list:
    ticker = yf.Ticker(stock_symbol)
    df = ticker.history(period="1d", interval="5m")
    if df.empty:
        return []
    stock_data = [{"time": str(idx), "price": row["Close"]} for idx, row in df.iterrows()]
    return stock_data

def get_live_news(stock_symbol: str) -> list:
    load_dotenv()
    gnews_token = os.getenv("GNEWS_API_KEY", "demo")
    url = f"https://gnews.io/api/v4/search?q={stock_symbol}&lang=en&max=10&token={gnews_token}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            articles = [article['title'] for article in data.get('articles', [])]
            if articles:
                return articles
        else:
            print(f"⚠️ GNews request failed (status {response.status_code})")
    except Exception as e:
        print(f"⚠️ GNews fetch failed: {e}")

    print(f"🔄 Falling back to Yahoo Finance news for {stock_symbol}...")
    ticker = yf.Ticker(stock_symbol)
    try:
        yf_news = ticker.news
        return [article.get("title") for article in yf_news if "title" in article]
    except Exception as e:
        print(f"❌ Yahoo Finance news fetch failed: {e}")
        return []

def run_analysis_for_stock(stock_symbol: str) -> dict | None:
    print(f"\n{'='*20}\nANALYZING: {stock_symbol}\n{'='*20}")
    encoder_instance = MyEncoder()
    headlines = get_live_news(stock_symbol)
    if not headlines:
        print(f"⚠️ No news found for {stock_symbol}, using fallback headline.")
        headlines = [f"No major recent news found for {stock_symbol}."]
    
    vectors_list = [encoder_instance(h) for h in headlines]
    vectors = np.array(vectors_list).astype('float32')
    embedding_dim = vectors.shape[1]
    faiss_index = faiss.IndexFlatL2(embedding_dim)
    faiss_index.add(vectors)
    print(f"✅ FAISS index for {stock_symbol} built with {faiss_index.ntotal} vectors.")
    
    stock_data = get_live_stock_data(stock_symbol)
    if not stock_data:
        print(f"❌ Could not fetch live stock data for {stock_symbol}.")
        return None

    _, percent_change = is_movement_significant(stock_data, threshold=2.0)
    movement = "increased" if percent_change > 0 else "decreased"
    print(f"📊 Stock movement: {percent_change:.2f}% ({movement}).")

    chart_path = generate_chart_image(stock_data, save_path=f"temp_chart_{stock_symbol}.png")
    query_text = f"Stock price for {stock_symbol} {movement} by {percent_change:.2f}%."
    query_vector_np = np.array([encoder_instance(query_text)]).astype('float32')
    
    distances, indices = faiss_index.search(query_vector_np, k=min(3, len(headlines)))
    retrieved_headlines = [headlines[i] for i in indices[0]]
    print(f"📰 Retrieved Headlines: {retrieved_headlines}")

    explanation = get_market_narrative(
        chart_image_path=chart_path,
        time_series_data={"ticker": stock_symbol, "data": stock_data},
        retrieved_headlines=retrieved_headlines
    )
    print("\n--- FINAL EXPLANATION ---")
    print(explanation)
    print("-------------------------\n")
    
    result_data = {
        "stock_symbol": stock_symbol,
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "price_change_percent": round(percent_change, 2),
        "retrieved_headlines": retrieved_headlines,
        "ai_explanation": explanation
    }
    
    os.makedirs("rag/data", exist_ok=True)
    rag_data_path = "rag/data/market_events_log.txt"
    summary_for_rag = (
        f"Analysis for {stock_symbol} on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC:\n"
        f"The stock price changed by {percent_change:.2f}%. "
        f"The AI-generated narrative for this event is: {explanation}\n\n"
    )
    with open(rag_data_path, 'a') as f:
        f.write(summary_for_rag)
    print(f"✅ Summary appended to RAG knowledge base: {rag_data_path}")
    
    os.remove(chart_path)
    return result_data

# --- FastAPI Code Starts Here ---
app = FastAPI()

class AnalysisRequest(BaseModel):
    stock_symbol: str

@app.websocket("/ws/stock_updates/{stock_symbol}")
async def websocket_endpoint(websocket: WebSocket, stock_symbol: str):
    await websocket.accept()
    
    # FIX: shorter interval (10s) and safe exception handling
    polling_interval = 10
    
    try:
        while True:
            try:
                print(f"Fetching new report for {stock_symbol}...")
                result = run_analysis_for_stock(stock_symbol)
                if result:
                    await websocket.send_json(result)
            except Exception as e:
                print(f"❌ Error during analysis loop: {e}")
                # You might not want to send an error message to the client here
            
            await asyncio.sleep(polling_interval)
            
    except Exception as e:
        print(f"WebSocket connection closed: {e}")
    finally:
        await websocket.close()

@app.post("/analyze_stock")
async def analyze_stock(request_data: AnalysisRequest):
    stock_symbol = request_data.stock_symbol
    result = run_analysis_for_stock(stock_symbol)
    if result:
        return result
    else:
        return {"error": f"Failed to analyze stock: {stock_symbol}"}