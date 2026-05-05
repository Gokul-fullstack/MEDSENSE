from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from model import train_all_models
from image_processing import extract_features, extract_skin_features

app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config["UPLOAD_FOLDER"] = os.path.join(app.static_folder, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

# Ensure upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Train all models at startup
print("[*] Training models...")
all_models = train_all_models()
for name, info in all_models.items():
    print(f"  [OK] {name}: {info['accuracy']}% accuracy")
print("[READY] All models ready!\n")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    """Serve the main SPA page."""
    model_accuracies = {k: v["accuracy"] for k, v in all_models.items()}
    return render_template("index.html", accuracies=model_accuracies)


@app.route("/api/models", methods=["GET"])
def get_models():
    """Return available models and their accuracies."""
    return jsonify({
        name: {"accuracy": info["accuracy"]}
        for name, info in all_models.items()
    })


@app.route("/api/predict/breast_cancer", methods=["POST"])
def predict_breast_cancer():
    """Breast cancer prediction — supports image + optional manual features."""
    image_features = None

    # Check for image upload
    if "image" in request.files and request.files["image"].filename != "":
        image_file = request.files["image"]
        if not allowed_file(image_file.filename):
            return jsonify({"error": "Allowed image types: png, jpg, jpeg, bmp"}), 400

        filename = secure_filename(image_file.filename)
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        image_file.save(image_path)

        try:
            image_features = extract_features(image_path)
        except Exception as exc:
            return jsonify({"error": f"Image processing failed: {exc}"}), 400

    # Get manual features or use image-extracted ones
    def get_feature(name, default=None):
        val = request.form.get(name, "")
        if val.strip() == "":
            return default
        try:
            return float(val)
        except ValueError:
            return default

    radius = get_feature("radius", image_features.get("radius") if image_features else 14.13)
    texture = get_feature("texture", image_features.get("texture") if image_features else 19.29)
    perimeter = get_feature("perimeter", image_features.get("perimeter") if image_features else 91.97)
    area = get_feature("area", image_features.get("area") if image_features else 654.89)

    model_info = all_models["breast_cancer"]
    label, probability = model_info["predict"](model_info["model"], model_info["scaler"],
                                                [radius, texture, perimeter, area])

    return jsonify({
        "prediction": label,
        "confidence": round(probability * 100, 2),
        "features_used": {
            "radius": round(radius, 2),
            "texture": round(texture, 2),
            "perimeter": round(perimeter, 2),
            "area": round(area, 2),
        },
        "image_features": image_features,
        "model_accuracy": model_info["accuracy"],
    })


@app.route("/api/predict/diabetes", methods=["POST"])
def predict_diabetes():
    """Diabetes risk prediction from clinical features."""
    try:
        age = float(request.form.get("age", 0))
        bmi = float(request.form.get("bmi", 0))
        bp = float(request.form.get("bp", 0))
        cholesterol = float(request.form.get("cholesterol", 0))
        insulin = float(request.form.get("insulin", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Please enter valid numeric values."}), 400

    model_info = all_models["diabetes"]
    label, probability = model_info["predict"](model_info["model"], model_info["scaler"],
                                                [age, bmi, bp, cholesterol, insulin])

    return jsonify({
        "prediction": label,
        "confidence": round(probability * 100, 2),
        "features_used": {
            "age": age, "bmi": bmi, "blood_pressure": bp,
            "cholesterol": cholesterol, "insulin": insulin,
        },
        "model_accuracy": model_info["accuracy"],
    })


@app.route("/api/predict/heart", methods=["POST"])
def predict_heart():
    """Heart disease risk prediction."""
    try:
        age = float(request.form.get("age", 0))
        cholesterol = float(request.form.get("cholesterol", 0))
        bp = float(request.form.get("bp", 0))
        heart_rate = float(request.form.get("heart_rate", 0))
        chest_pain = float(request.form.get("chest_pain", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Please enter valid numeric values."}), 400

    model_info = all_models["heart"]
    label, probability = model_info["predict"](model_info["model"], model_info["scaler"],
                                                [age, cholesterol, bp, heart_rate, chest_pain])

    return jsonify({
        "prediction": label,
        "confidence": round(probability * 100, 2),
        "features_used": {
            "age": age, "cholesterol": cholesterol, "blood_pressure": bp,
            "max_heart_rate": heart_rate, "chest_pain_type": int(chest_pain),
        },
        "model_accuracy": model_info["accuracy"],
    })


@app.route("/api/predict/lung", methods=["POST"])
def predict_lung():
    """Lung cancer risk prediction."""
    try:
        smoking_years = float(request.form.get("smoking_years", 0))
        age = float(request.form.get("age", 0))
        family_history = float(request.form.get("family_history", 0))
        pollution = float(request.form.get("pollution", 0))
        exercise = float(request.form.get("exercise", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Please enter valid numeric values."}), 400

    model_info = all_models["lung"]
    label, probability = model_info["predict"](model_info["model"], model_info["scaler"],
                                                [smoking_years, age, family_history, pollution, exercise])

    return jsonify({
        "prediction": label,
        "confidence": round(probability * 100, 2),
        "features_used": {
            "smoking_years": smoking_years, "age": age,
            "family_history": int(family_history),
            "pollution_exposure": pollution, "exercise_hours": exercise,
        },
        "model_accuracy": model_info["accuracy"],
    })


@app.route("/api/predict/skin", methods=["POST"])
def predict_skin():
    """Skin lesion prediction — supports image + optional manual features."""
    image_features = None

    if "image" in request.files and request.files["image"].filename != "":
        image_file = request.files["image"]
        if not allowed_file(image_file.filename):
            return jsonify({"error": "Allowed image types: png, jpg, jpeg, bmp"}), 400

        filename = secure_filename(image_file.filename)
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        image_file.save(image_path)

        try:
            image_features = extract_skin_features(image_path)
        except Exception as exc:
            return jsonify({"error": f"Image processing failed: {exc}"}), 400

    def get_feature(name, default=0.5):
        val = request.form.get(name, "")
        if val.strip() == "":
            return image_features.get(name, default) if image_features else default
        try:
            return float(val)
        except ValueError:
            return default

    asymmetry = get_feature("asymmetry", 0.5)
    border = get_feature("border_irregularity", 0.5)
    color = get_feature("color_variance", 0.5)
    diameter = get_feature("diameter", 6.0)
    texture = get_feature("texture_score", 0.5)

    model_info = all_models["skin"]
    label, probability = model_info["predict"](model_info["model"], model_info["scaler"],
                                                [asymmetry, border, color, diameter, texture])

    return jsonify({
        "prediction": label,
        "confidence": round(probability * 100, 2),
        "features_used": {
            "asymmetry": round(asymmetry, 3),
            "border_irregularity": round(border, 3),
            "color_variance": round(color, 3),
            "diameter": round(diameter, 2),
            "texture_score": round(texture, 3),
        },
        "image_features": image_features,
        "model_accuracy": model_info["accuracy"],
    })


if __name__ == "__main__":
    app.run(debug=True)