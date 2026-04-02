# Skin Disease Detection AI

This project is a deep learning-based web application that detects skin diseases from images using a ResNet50 model.

## Features

* Upload skin image
* Predict disease type
* Confidence score visualization
* Top-3 predictions with probability bars

## Tech Stack

* Python
* PyTorch
* Streamlit
* Computer Vision (ResNet50)

## Model Details

* Trained on HAM10000 dataset
* Handles class imbalance using weighted loss
* Achieves ~80% validation accuracy

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Note

The trained model file (`skin_model.pth`) is not included due to size limits. Please download it separately or train the model using provided code.

## Future Improvements

* Grad-CAM visualization
* Deployment to cloud
* Multi-dataset training (ISIC + HAM10000)
