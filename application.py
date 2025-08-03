import os
from flask import Flask, request, render_template, send_from_directory
from imageProcessing import process_image

UPLOAD_FOLDER = "static"

application = Flask(__name__)
application.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@application.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            original_path = os.path.join(application.config["UPLOAD_FOLDER"], "uploaded.jpg")
            file.save(original_path)

            # Process the image (example: convert to grayscale)
            processed_path = os.path.join(application.config["UPLOAD_FOLDER"], "processed.jpg")
            process_image(original_path, processed_path)

            return render_template("index.html", processed_image="processed.jpg")

    return render_template("index.html", processed_image=None)

# For serving static images
@application.route("/static/<filename>")
def static_files(filename):
    return send_from_directory(application.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    application.run(host="0.0.0.0", port=8080, debug=True)