# Bank Customer Churn Prediction

A Streamlit web app that predicts customer churn using a trained SVM model.

## Features

- Input customer profile data
- Predict churn probability using SVM classifier
- Real-time predictions with confidence scores

## Model Details

- **Algorithm**: Support Vector Machine (SVM) with RBF kernel
- **Features**: 23 engineered features after PCA dimensionality reduction
- **Preprocessing**: Outlier handling, encoding, scaling
- **Performance**: ~95% accuracy on test set

## Deployment

This app is deployed on Streamlit Cloud.

## Local Development

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Files

- `streamlit_app.py`: Main Streamlit application
- `FINAL_MODEL.joblib`: Trained SVM model pipeline
- `preprocessing_pipeline.joblib`: Data preprocessing pipeline
- `requirements.txt`: Python dependencies