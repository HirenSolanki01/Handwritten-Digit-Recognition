
# Handwritten Digit Recognition (0–9)

## Project Overview

This project implements a machine learning system to recognize handwritten digits from 0 to 9 using 8×8 grayscale images.

It uses the built-in **Scikit-learn Digits Dataset** and compares three classification approaches:

- Dummy Classifier (Baseline)
- K-Nearest Neighbors (KNN)
- Logistic Regression

The models are evaluated using stratified 5-fold cross-validation and a separate test dataset.

## Dataset

- **Source:** `sklearn.datasets.load_digits()`
- **Total samples:** 1,797
- **Image dimensions:** 8 × 8 pixels
- **Features:** 64 pixel values
- **Classes:** Digits 0–9
- **Pixel range:** 0–16

No external dataset download is required.

## Project Structure

```text
Handwritten-Digit-Recognition/
│
├── artifacts/
│   ├── model.joblib
│   ├── cv_results.csv
│   └── final_metrics.csv
│
├── outputs/
│   ├── sample_digits.png
│   ├── class_distribution.png
│   ├── pixel_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── misclassified_images.png
│
├── notebooks/
│   └── digit_recognition.ipynb
│
├── data/
│   └── README.md
│
├── src/
│   └── __init__.py
│
├── train.py
├── predict.py
├── example_input.json
├── requirements.txt
├── README.md
└── .gitignore
```

*The `artifacts/` and `outputs/` files are generated after running the training script.*

## Technologies Used

- Python 3.10+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Handwritten-Digit-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Model Training

Run the training script:

```bash
python train.py
```

The script performs:

1. Dataset loading and exploration.
2. Stratified 80/20 train-test split.
3. Data preprocessing using Scikit-learn pipelines.
4. Stratified 5-fold cross-validation.
5. Comparison of Dummy, KNN, and Logistic Regression models.
6. Selection of the best model using cross-validation macro F1.
7. Final evaluation on the test dataset.
8. Confusion matrix and misclassification analysis.
9. Saving the trained model and evaluation outputs.

Generated files are saved in:

- `artifacts/` – trained model and evaluation CSV files.
- `outputs/` – visualizations and error analysis.

## Making Predictions

The project includes a command-line prediction script that accepts an 8×8 pixel matrix in JSON format.

Run:

```bash
python predict.py example_input.json
```

### Example Input

```json
[
  [0,0,5,13,9,1,0,0],
  [0,0,13,15,10,15,5,0],
  [0,3,15,2,0,11,8,0],
  [0,4,12,0,0,8,8,0],
  [0,5,8,0,0,9,8,0],
  [0,4,11,0,1,12,7,0],
  [0,2,14,5,10,12,0,0],
  [0,0,6,13,10,0,0,0]
]
```

### Example Output

```json
{
  "predicted_digit": 0,
  "probabilities": {
    "0": 0.98,
    "1": 0.001,
    "2": 0.001,
    "3": 0.001,
    "4": 0.001,
    "5": 0.001,
    "6": 0.001,
    "7": 0.001,
    "8": 0.01,
    "9": 0.003
  }
}
```

*The output above is illustrative. Actual predictions and probabilities depend on the trained model.*

### Input Validation

The prediction script checks that:

- Input contains exactly 8 rows and 8 columns.
- Pixel values are numeric and finite.
- Pixel values are within the range 0–16.
- The trained model exists before prediction.

## Evaluation Metrics

Models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
- Cross-validation Macro F1-score
- Training and evaluation runtime

Macro-averaged metrics give equal importance to all ten digit classes.

## Important Consideration: Real-World Images

The model is trained on standardized 8×8 grayscale digit images. A photograph captured using a mobile camera cannot be passed directly to this model.

Real-world images require preprocessing, including:

1. Digit detection and cropping.
2. Background removal or thresholding.
3. Conversion to grayscale.
4. Resizing to 8×8 pixels.
5. Pixel intensity normalization to the expected 0–16 range.
6. Proper digit centering and alignment.

Differences in handwriting, image quality, rotation, and positioning can affect prediction accuracy.

## Reproducibility

The project uses fixed random states for reproducible data splitting and cross-validation.

To reproduce the results, run:

```bash
python train.py
python predict.py example_input.json
```

## Future Improvements

- Add support for uploaded handwritten images.
- Build a web interface using Flask or Streamlit.
- Experiment with Support Vector Machines and Random Forest.
- Improve preprocessing for real-world handwritten digits.
- Deploy the model as a REST API.

## Author

**Hiren V. Solanki**

B.Tech – Computer Engineering

GitHub: [HirenSolanki01](https://github.com/HirenSolanki01)
