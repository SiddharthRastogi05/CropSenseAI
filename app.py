from pathlib import Path

from flask import Flask, jsonify, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

from utils.preprocess import preprocess_image

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
MODEL_PATH = BASE_DIR / "model" / "model.h5"
CLASS_LABELS = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Mosaic Virus",
    "Yellow Leaf Curl Virus",
    "Healthy",
]
DEFAULT_TREATMENTS = {
    "organic": "Consult a local agronomist for an organic treatment suitable for this disease.",
    "chemical": "Use a crop-safe fungicide or pesticide only after confirming the disease class.",
    "prevention": "Isolate affected plants, monitor spread, and keep the field clean and well ventilated.",
}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
model = load_model(MODEL_PATH)
MODEL_INPUT_SIZE = tuple(model.input_shape[1:3])


@app.route("/")
def home():
    return jsonify({"message": "Backend is ready!"})


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Please choose an image file."}), 400

    filename = secure_filename(file.filename)
    if not filename:
        return jsonify({"error": "Invalid file name."}), 400

    try:
        ph = float(request.form.get("ph", 0) or 0)
    except (TypeError, ValueError):
        ph = 0.0

    try:
        moisture = float(request.form.get("moisture", 0) or 0)
    except (TypeError, ValueError):
        moisture = 0.0

    soil_type = (request.form.get("soilType", "") or "").strip()

    soil_advice_parts = []

    if ph == 0:
        soil_advice_parts.append("Soil pH was not provided.")
    elif ph < 5.5:
        soil_advice_parts.append("Soil is too acidic. Add lime.")
    elif ph > 7.5:
        soil_advice_parts.append("Soil is alkaline. Add sulfur.")
    else:
        soil_advice_parts.append("Soil pH is optimal.")

    if moisture == 0:
        soil_advice_parts.append("Soil moisture was not provided.")
    elif moisture < 30:
        soil_advice_parts.append("Soil is dry. Increase irrigation.")
    elif moisture > 70:
        soil_advice_parts.append("Soil is too wet. Improve drainage.")
    else:
        soil_advice_parts.append("Moisture level is balanced.")

    if soil_type == "Clay":
        soil_advice_parts.append("Clay soil retains water, monitor drainage.")
    elif soil_type == "Sandy":
        soil_advice_parts.append("Sandy soil drains quickly, water frequently.")
    elif soil_type == "Loamy":
        soil_advice_parts.append("Loamy soil is ideal for crop growth.")
    elif soil_type:
        soil_advice_parts.append(f"{soil_type} soil selected. Monitor crop response and adjust field practices accordingly.")
    else:
        soil_advice_parts.append("Soil type was not provided.")

    soil_advice = " ".join(soil_advice_parts)

    filepath = UPLOAD_FOLDER / filename
    file.save(filepath)

    try:
        img = preprocess_image(filepath, target_size=MODEL_INPUT_SIZE)
        prediction = model.predict(img, verbose=0)[0]
        predicted_class = int(prediction.argmax())
        confidence = float(prediction.max())
        disease = CLASS_LABELS[predicted_class] if predicted_class < len(CLASS_LABELS) else f"Class {predicted_class}"
        healthy = disease == "Healthy"
        severity = "Low" if healthy else "High" if confidence >= 0.85 else "Medium" if confidence >= 0.60 else "Low"

        return jsonify(
            {
                "class": predicted_class,
                "prediction": disease,
                "confidence": confidence,
                "disease": disease,
                "healthy": healthy,
                "severity": severity,
                "treatments": DEFAULT_TREATMENTS,
                "environmental": "Based on current conditions.",
                "soilAdvice": soil_advice,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500
    finally:
        if filepath.exists():
            filepath.unlink()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
