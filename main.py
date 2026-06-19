from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import os

app = FastAPI(
    title="Sentiment Analysis NLP API",
    description="A microservice serving a TF-IDF Logistic Regression model tracked via MLflow.",
    version="1.0.0"
)


# 1. Define the Expected Payload
class ReviewRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float


# Global variable to hold our model in memory
model = None


# 2. The Boot Sequence (Cold Start)
@app.on_event("startup")
def load_model():
    global model
    print("Initializing API and loading MLflow model...")

    # In production, MLflow gives each run a unique ID.
    # For local development, we point directly to the local artifact path where MLflow saved it.
    # Note: If your path differs slightly based on MLflow's UI, update this string.
    # The safest local way is to look in your 'mlruns' or 'mlflow_data' folder for the exact run ID.
    mlflow.set_tracking_uri("http://localhost:5001")
    try:
        # We will dynamically fetch the absolute latest run from our experiment
        experiment = mlflow.get_experiment_by_name("Sentiment_Analysis_IMDB")
        latest_run = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        ).iloc[0]

        run_id = latest_run.run_id
        model_uri = f"runs:/{run_id}/sentiment_model"

        model = mlflow.sklearn.load_model(model_uri)
        print(f"Successfully loaded model from run: {run_id}")
    except Exception as e:
        print(f"CRITICAL ERROR loading model: {e}")


# 3. The Prediction Endpoint
@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(request: ReviewRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently unavailable or loading.")

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text payload cannot be empty.")

    try:
        # The Scikit-Learn Pipeline automatically handles the TF-IDF vectorization!
        prediction = model.predict([request.text])[0]
        probabilities = model.predict_proba([request.text])[0]

        # Map the 0/1 output back to human-readable text
        sentiment_label = "Positive" if prediction == 1 else "Negative"
        confidence_score = max(probabilities)

        return SentimentResponse(
            sentiment=sentiment_label,
            confidence=round(confidence_score, 4)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Health Check
@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}