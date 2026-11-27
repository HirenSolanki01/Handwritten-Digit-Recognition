
import json
import os
import sys
import joblib
import numpy as np

MODEL_PATH = "artifacts/model.joblib"


def predict_digit(pixel_matrix):

    try:
        matrix = np.asarray(pixel_matrix, dtype=float)
    except (ValueError, TypeError):
        raise ValueError("Input must contain numeric pixel values.")

    if matrix.shape != (8, 8):
        raise ValueError("Invalid input! Image must be 8 x 8 pixels.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Pixel values must be finite numbers.")

    if np.any(matrix < 0) or np.any(matrix > 16):
        raise ValueError("Pixel values must be between 0 and 16.")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Please run python train.py first."
        )

    model = joblib.load(MODEL_PATH)

    features = matrix.reshape(1, 64)

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    result = {
        "predicted_digit": int(prediction),
        "probabilities": {
            str(int(label)): round(float(prob), 6)
            for label, prob in zip(model.classes_, probabilities)
        }
    }

    return result


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python predict.py example_input.json")
        sys.exit(1)

    input_file = sys.argv[1]

    try:
        with open(input_file, "r") as file:
            pixel_matrix = json.load(file)

        result = predict_digit(pixel_matrix)

        print("\n========== PREDICTION RESULT ==========")
        print(json.dumps(result, indent=4))

    except (ValueError, TypeError, OSError, json.JSONDecodeError) as error:
        print("Error:", error)
        sys.exit(1)
