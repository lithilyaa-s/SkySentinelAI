# SkySentinel AI

SkySentinel AI is an image classifier that distinguishes birds from drones. It includes a Streamlit app for trying the classifier, TensorFlow training and evaluation scripts, a labeled image dataset, and saved Keras models.

## Features

- Classifies an uploaded image as a **bird** or a **drone**.
- Displays the prediction confidence and probabilities for both classes.
- Includes a Streamlit interface for JPG, JPEG, and PNG images.
- Provides scripts to train CNN and EfficientNetB0 models and evaluate the EfficientNet model.

## Run the app

### Requirements

- Python with the packages listed in `requirements.txt`
- Git LFS to download the model files

### Setup

Install Git LFS and initialize it before cloning so the model files are downloaded:

```powershell
git lfs install
git clone https://github.com/lithilyaa-s/SkySentinelAI.git
cd SkySentinelAI
```

Create and activate a virtual environment, then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the app from the repository root:

```powershell
streamlit run app/app.py
```

The app loads `models/efficientnet.keras`, accepts JPG, JPEG, and PNG images, and resizes each image to 224 x 224 pixels before prediction.

## Training and evaluation

Run these commands from the repository root after installing the dependencies. Training scripts expect the dataset under `data/classification_dataset/`.

```powershell
python src/training/train.py
python src/training/transfer_learning.py
python src/evaluation/evaluate.py
```

The CNN training script saves its best checkpoint to `models/best_cnn.keras` and its final model to `models/final_cnn.keras`. The transfer-learning script saves `models/efficientnet.keras`. Evaluation prints a classification report and writes a confusion matrix to `reports/confusion_matrix.png`.

## Dataset

The image dataset is organized into `train`, `valid`, and `test` splits, each with `bird` and `drone` class directories:

```text
data/classification_dataset/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

The project also includes the original dataset ZIP archives in `data/classification_dataset/`.

## Project structure

```text
app/       Streamlit application and UI components
data/      Dataset archives and labeled images
models/    Saved Keras models (tracked with Git LFS)
reports/   Evaluation outputs
src/       Training, evaluation, preprocessing, and inference scripts
```