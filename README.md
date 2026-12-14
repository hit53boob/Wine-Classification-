# Wine Classification: Random Forest Before and After PCA

Streamlit app using `sklearn.datasets.load_wine()` (178 samples, 13 input features, 3 classes).

## Features
- Explore and download the built-in Wine dataset
- Train Random Forest on original features
- Train StandardScaler + PCA + Random Forest on reduced features
- Compare test accuracy, macro precision/recall/F1, confusion matrices
- Enter 13 feature values and predict using either trained model

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Create a public GitHub repository and upload `app.py`, `requirements.txt`, and `README.md` to its root.
2. Sign in at https://share.streamlit.io with GitHub.
3. Create an app from the repository, choose the `main` branch and `app.py` as the entrypoint, then deploy.
4. Click **Training** → **Train and evaluate both models** before using Comparison or Prediction.

Training is session-based, not persisted across restarts. Changing sidebar settings clears trained models. This is a teaching/demo app, not a production wine authentication system.
