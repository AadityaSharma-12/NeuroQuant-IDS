# NeuroQuant IDS

A network intrusion detection system combining classical machine learning classifiers with deep learning models (MLP, LSTM, Autoencoder) trained on the NSL-KDD dataset. Includes a Flask API server and interactive web dashboard for real-time traffic classification.

---

## Features

- **Binary classification** — Normal vs. Attack
- **Multi-class classification** — Normal, DoS, Probe, R2L, U2R
- **9 models** — LSVM, QSVM, KNN, LDA, QDA, MLP, LSTM, Autoencoder (binary & multi)
- **Flask REST API** (`/predict`) with CORS support
- **Interactive dashboard** (`dashboard.html`) — submit network feature vectors and compare all model predictions side-by-side
- **ROC curves & confusion matrices** for every model

---

## Repository Structure

```
NeuroQuant-IDS/
├── datasets/
│   ├── KDDTrain+.txt          # NSL-KDD training set
│   └── KDDTest+.txt           # NSL-KDD test set
├── models/                    # Trained sklearn (.pkl) and Keras (.json) models
├── weights/                   # Keras model weights (.h5)
├── plots/                     # Accuracy, loss, ROC, and confusion matrix plots
├── labels/                    # Label encoding reference files
├── Data_Preprocessing_NSL_KDD.ipynb   # Preprocessing pipeline
├── Classifiers_NSL_KDD.ipynb          # Classical ML classifiers
├── Intrusion_Detection_NSL_KDD.ipynb  # Deep learning models (MLP, LSTM, AE)
├── server.py                  # Flask API server
├── dashboard.html             # Web dashboard UI
└── requirements.txt
```

---

## Dataset

**NSL-KDD** — Canadian Institute for Cybersecurity  
An improved version of the KDD Cup 1999 dataset with no duplicate records.  
https://www.unb.ca/cic/datasets/nsl.html

Attack categories:
| Class | Description |
|-------|-------------|
| DoS | Denial of Service (neptune, smurf, pod, …) |
| Probe | Surveillance/scanning (satan, ipsweep, nmap, …) |
| R2L | Remote-to-Local (guess_passwd, ftp_write, …) |
| U2R | User-to-Root (buffer_overflow, rootkit, …) |

---

## Models

| Model | Type | Binary | Multi-class |
|-------|------|--------|-------------|
| Linear SVM | sklearn | ✓ | ✓ |
| RBF SVM | sklearn | ✓ | ✓ |
| K-Nearest Neighbors | sklearn | ✓ | ✓ |
| Linear Discriminant Analysis | sklearn | ✓ | ✓ |
| Quadratic Discriminant Analysis | sklearn | ✓ | ✓ |
| Multi-Layer Perceptron | Keras | ✓ | ✓ |
| LSTM | Keras | ✓ | — |
| Autoencoder | Keras | ✓ | ✓ |

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/AadityaSharma-12/NeuroQuant-IDS.git
cd NeuroQuant-IDS

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate preprocessed datasets (first run only)
#    Open and run Data_Preprocessing_NSL_KDD.ipynb in Jupyter
```

---

## Running the Notebooks

Open in **Jupyter Notebook** or **Google Colab** and execute cells top-to-bottom:

| Notebook | Purpose |
|----------|---------|
| `Data_Preprocessing_NSL_KDD.ipynb` | Feature encoding, scaling, CSV export |
| `Classifiers_NSL_KDD.ipynb` | Train/evaluate sklearn classifiers |
| `Intrusion_Detection_NSL_KDD.ipynb` | Train/evaluate MLP, LSTM, Autoencoder |

> Run cells in order to avoid dependency errors.

---

## Running the API Server

```bash
python server.py
```

Server starts at `http://localhost:5000`.  
Open `http://localhost:5000` in a browser to launch the dashboard.

### `/predict` — POST

Send a JSON body with a `features` object containing NSL-KDD feature key-value pairs:

```json
{
  "features": {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 181,
    "dst_bytes": 5450,
    ...
  }
}
```

Response returns predictions from all loaded models for both binary and multi-class tasks.

### `/health` — GET

Returns loaded model count and class labels.

---

## References

- Cosimo Ieracitano, Ahsan Adeel, Francesco Carlo Morabito, Amir Hussain — *A Novel Statistical Analysis and Autoencoder Driven Intelligent Intrusion Detection Approach*, Neurocomputing (2019). https://doi.org/10.1016/j.neucom.2019.11.016
- NSL-KDD Dataset — Canadian Institute for Cybersecurity. https://www.unb.ca/cic/datasets/nsl.html
