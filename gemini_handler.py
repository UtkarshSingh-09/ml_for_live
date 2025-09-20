import os
import json
import google.generativeai as genai
from PIL import Image

# --- Configuration ---
# Load the API key from the environment variable
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable not set!")

genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-pro-vision')


def get_market_narrative(chart_image_path: str, time_series_data: dict, retrieved_headlines: list) -> str:
    """
    Generates a financial explanation using the RAG approach with Gemini Pro Vision.
    """
    try:
        img = Image.open(chart_image_path)
        numerical_data_str = json.dumps(time_series_data, indent=2)

        # Format the retrieved headlines for the prompt
        headlines_str = "\n- ".join(retrieved_headlines)

        # --- This is the updated RAG prompt ---
        prompt_parts = [
            "You are an expert financial analyst. Your task is to provide a concise explanation for a stock's movement based on a holistic analysis of its chart, raw data, and the MOST RELEVANT, real-time news context provided below.",
            "\n**Retrieved Real-Time News Context:**\n",
            f"- {headlines_str}",
            "\n**Analyze this stock chart image:**\n",
            img,
            "\n**Here is the corresponding numerical time-series data:**\n",
            f"```json\n{numerical_data_str}\n```",
            "\n**Based on the retrieved context AND the other data, provide a one-sentence explanation for the event shown in the chart. Prioritize the retrieved news in your reasoning.**"
        ]

        print("🧠 Augmenting prompt and calling Gemini...")
        response = model.generate_content(prompt_parts)
        return response.text.strip()

    except FileNotFoundError:
        return "Error: Chart image not found at the specified path."
    except Exception as e:
        print(f"An error occurred: {e}")
        return f"Error: Could not generate explanation. Details: {e}"