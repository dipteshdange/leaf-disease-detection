from flask import Flask, render_template, request
import os, json
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ✅ Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("model/cnn_model.h5")

with open("disease_info.json") as f:
    disease_info = json.load(f)

labels = list(disease_info.keys())

def predict_disease(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    prediction = model.predict(img)
    confidence = round(np.max(prediction) * 100, 2)
    index = np.argmax(prediction)

    return labels[index], confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['leaf']
    filename = file.filename.replace(" ", "_")

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    predicted_disease, confidence = predict_disease(filepath)

    # ✅ REJECTION LOGIC (CRITICAL)
    if confidence < 85:
        predicted_disease = "No disease detected"

        info = {
            "treatment": "Leaf appears healthy",
            "prevention": "Maintain proper watering and nutrition",
            "fertilizer": "Organic compost recommended"
        }
    else:
        info = disease_info[predicted_disease]

    image_url = f"uploads/{filename}"

    return render_template(
        'result.html',
        image=image_url,
        disease=predicted_disease,
        confidence=confidence,
        treatment=info["treatment"],
        prevention=info["prevention"],
        fertilizer=info["fertilizer"]
    )





if __name__ == "__main__":
    app.run(debug=True)
