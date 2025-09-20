import pathway as pw
from sentence_transformers import SentenceTransformer

# A simple embedding model that runs on your machine
class MyEncoder:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
    def __call__(self, texts):
        return [self.model.encode(text) for text in texts]

def run_pipeline():
    # 1. INGEST: Read a stream of news data from a JSON file.
    # In a real app, this could be a Kafka stream or API.
    news_stream = pw.io.json.read("./live_news_data", schema={"headline": str, "source": str}, mode="streaming")

    # 2. EMBED: Use the embedding model to create vectors for each headline.
    embedded_data = news_stream.select(
        vector=pw.ml.apply_embedding(news_stream.headline, encoder=MyEncoder())
    )

    # 3. INDEX: Build a live vector index that updates as new data arrives.
    index = pw.ml.index.build_vector_index(embedded_data, "vector")

    # 4. EXPOSE: Make the index queryable by your main backend application.
    # Pathway can expose this through a REST API or be run in the same process.
    # For the hackathon, you'll likely query the index object directly.
    pw.run() # This command starts the continuous pipeline.