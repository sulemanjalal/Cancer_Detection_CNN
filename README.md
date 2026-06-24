# Cancer Detection Using CNN

Binary classification of histopathology images (**Benign** vs **Malignant**) with a custom CNN built in TensorFlow/Keras.

## Project Structure

```
Cancer_Detection_CNN/
├── app/
│   └── streamlit_app.py    # Web UI (upload + confidence score)
├── data/
│   ├── benign/             # Benign images
│   └── malignant/          # Malignant images
├── models/
│   └── cancer_model.h5     # Saved after training
├── results/
│   └── confusion_matrix.png
├── src/
│   ├── model.py            # Custom CNN architecture
│   ├── preprocess.py       # Normalization + augmentation
│   ├── train.py            # Training script
│   └── evaluate.py         # Accuracy + confusion matrix
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Place images in `data/benign/` and `data/malignant/`.

## Train

```bash
python -m src.train
```

Saves `models/cancer_model.h5`.

## Evaluate

```bash
python -m src.evaluate
```

Prints accuracy, confusion matrix, and saves `results/confusion_matrix.png`.

## Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Upload an image and view the prediction with confidence scores.

## Model Architecture

| Block | Layers |
|-------|--------|
| 1 | Conv2D(32) → ReLU → MaxPooling |
| 2 | Conv2D(64) → ReLU → MaxPooling |
| 3 | Conv2D(128) → ReLU → MaxPooling |
| Head | Flatten → Dense(128) → Dropout → Dense(1, sigmoid) |

**Augmentation:** flip, rotation, zoom, contrast  
**Normalization:** pixel values scaled to [0, 1]

## Disclaimer

Educational use only. Not for clinical diagnosis.
