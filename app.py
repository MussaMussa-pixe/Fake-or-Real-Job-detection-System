from fastapi import FastAPI, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import joblib
import re
import nltk
from nltk.corpus import stopwords
import uvicorn
import os

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

app = FastAPI(title="Fake Job Posting Detector API")

# Load model and vectorizer
VECTORIZER_PATH = 'vectorizer.joblib'
MODEL_PATH = 'model.joblib'

if os.path.exists(VECTORIZER_PATH) and os.path.exists(MODEL_PATH):
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    print("Model and vectorizer loaded successfully.")
else:
    print("Warning: Model files not found. Please run train_model.py first.")
    vectorizer = None
    model = None

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = [word for word in text.split() if word not in stop_words]
    return ' '.join(text)

class JobPosting(BaseModel):
    title: str = ""
    company_profile: str = ""
    description: str = ""
    requirements: str = ""
    benefits: str = ""

@app.post("/predict")
def predict_job(job: JobPosting):
    if not model or not vectorizer:
        return JSONResponse(status_code=500, content={"message": "Model not loaded"})

    # Combine text the same way as training
    combined_text = ' '.join([
        job.title,
        job.company_profile,
        job.description,
        job.requirements,
        job.benefits
    ])

    processed_text = preprocess_text(combined_text)
    
    X_input = vectorizer.transform([processed_text]).toarray()
    prediction = model.predict(X_input)
    probabilities = model.predict_proba(X_input)
    
    pred_label = int(prediction[0])
    prob_fake = float(probabilities[0][1])
    prob_real = float(probabilities[0][0])
    
    return {
        "fraudulent": pred_label == 1,
        "probability_fake": prob_fake,
        "probability_real": prob_real
    }

# Ensure the static directory exists
os.makedirs("static", exist_ok=True)

# Mount the static directory for CSS/JS
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
