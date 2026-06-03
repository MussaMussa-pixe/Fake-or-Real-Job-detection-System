# Real vs Fake Job Posting Prediction

A machine learning project that detects fraudulent job postings using Natural Language Processing (NLP) and a Graph Convolutional Network (GCN).

---

## Overview

Online job platforms are increasingly targeted by scammers posting fake job listings to collect personal information or defraud applicants. This project builds a classifier that distinguishes real job postings from fraudulent ones by analyzing the text content of job ads using TF-IDF feature extraction and a GCN-based deep learning model.

---

## Dataset

**File:** `fake_job_postings.csv`

The dataset contains job postings labeled as either real (`0`) or fraudulent (`1`). Key columns include:

| Column | Description |
|---|---|
| `title` | Job title |
| `company_profile` | Description of the hiring company |
| `description` | Full job description |
| `requirements` | Required qualifications |
| `benefits` | Offered benefits |
| `location` | Job location |
| `department` | Department name |
| `salary_range` | Offered salary range |
| `employment_type` | Full-time, part-time, etc. |
| `required_experience` | Experience level required |
| `required_education` | Education level required |
| `industry` | Industry sector |
| `function` | Job function/role |
| `fraudulent` | Target label (0 = real, 1 = fake) |

---

## Project Structure

```
├── real-fake-job-posting-prediction-eda-modeling.ipynb   # Main notebook
├── fake_job_postings.csv                                  # Dataset
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Inspected dataset shape, data types, and null values
- Visualized class distribution (fraudulent vs. non-fraudulent)
- Analyzed top 20 most frequent words in each class using bar charts

### 2. Data Preprocessing
- Filled missing text fields with empty strings
- Filled missing categorical fields with `"Unknown"` or `"Not Specified"`
- Applied text cleaning: lowercasing, digit removal, punctuation removal, and stopword filtering
- Concatenated all text columns (`title`, `company_profile`, `description`, `requirements`, `benefits`) into a single `text` feature

### 3. Feature Extraction
- Applied **TF-IDF Vectorization** with a vocabulary of 5,000 features to convert text into numerical representations

### 4. Graph Construction
- Built a **K-Nearest Neighbors (KNN) graph** (`k=5`) from the TF-IDF feature matrix to capture similarity relationships between job postings
- Converted the adjacency matrix to PyTorch Geometric's edge index format

### 5. Model — Graph Convolutional Network (GCN)
A two-layer GCN was defined and trained:

```
Input (5000) → GCNConv → ReLU → GCNConv → LogSoftmax → Output (2 classes)
```

- **Hidden units:** 16
- **Optimizer:** Adam (lr=0.01)
- **Loss:** Negative Log-Likelihood (NLL)
- **Epochs:** 100
- **Split:** 80% train / 20% test (mask-based)

### 6. Evaluation
- Classification report (precision, recall, F1-score)
- Confusion matrix (visualized as a heatmap)
- ROC curve with AUC score
- 10 sample predictions displayed in a formatted table

---

## Dependencies

Install the required packages with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk torch torch-geometric plotly tabulate
```

Then download NLTK stopwords:

```python
import nltk
nltk.download('stopwords')
```

> **Note:** `torch-geometric` installation depends on your CUDA version. Refer to the [official PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

---

## How to Run

1. Clone or download the repository.
2. Place `fake_job_postings.csv` in the same directory as the notebook.
3. Install all dependencies (see above).
4. Open and run the notebook:

```bash
jupyter notebook real-fake-job-posting-prediction-eda-modeling.ipynb
```

---

## Key Findings

- Fraudulent postings frequently use generic words like **work**, **experience**, **skills**, and **position**.
- Non-fraudulent postings lean more toward business-specific vocabulary: **company**, **business**, **customer**, **sales**, and **management**.
- The GCN model leverages structural similarities between job postings (via the KNN graph) in addition to text features, enabling it to capture patterns that a standard text classifier might miss.

---

## Results

| Metric | Value |
|---|---|
| Model | 2-layer GCN |
| Feature Extraction | TF-IDF (5000 features) |
| Graph Construction | KNN (k=5) |
| Evaluation | Accuracy, F1, ROC-AUC, Confusion Matrix |

> Exact metric values will appear in the notebook output after running all cells.

---

## License

This project is intended for educational and research purposes.
