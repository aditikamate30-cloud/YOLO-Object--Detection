from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model = YOLO(os.path.join(BASE_DIR, "best.pt"))


@app.route("/", methods=["GET", "POST"])
def home():

    result_image = None

    if request.method == "POST":

        file = request.files.get("image")

        if file is None or file.filename == "":
            return render_template("index.html")

        # Save uploaded image
        input_path = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        file.save(input_path)

        print("INPUT:", input_path)

        # Run YOLO
        results = model(input_path)

        # Draw detections on image
        output_image = results[0].plot()

        # Save result
        result_path = os.path.join(
            RESULT_FOLDER,
            "result.jpg"
        )

        cv2.imwrite(result_path, output_image)

        print("RESULT:", result_path)
        print("FILE EXISTS:", os.path.exists(result_path))

        result_image = "results/result.jpg"

    return render_template(
        "index.html",
        result_image=result_image
    )


if __name__ == "__main__":
    app.run(debug=True)