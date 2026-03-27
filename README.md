## A Deep Learning Model for Efficient  waste Management
An **AI-powered waste management system** that uses image processing and deep learning to classify areas as **clean or dirty** from uploaded images.
The system provides **real-time detection with location tracking and automated alerts** to help authorities manage waste efficiently.

## About
<!--Detailed Description about the project-->
This project is an AI-powered waste management system that analyzes images to detect whether an area is clean or dirty. It uses image processing and deep learning techniques to automatically classify waste in urban environments. The system processes images through preprocessing, feature extraction, and prediction for accurate results. It also supports real-time monitoring and location tracking to identify waste accumulation areas. This helps authorities take quick action and maintain clean and sustainable surroundings.
## Features
<!--List the features of the project as shown below-->
- AI-Based Waste Detection: Uses image processing and deep learning to identify whether an area is clean or dirty.
- Automatic Image Classification: Classifies waste areas accurately using trained machine learning models.
- Real-Time Monitoring: Detects waste from uploaded or captured images instantly.
- Location Tracking: Identifies the location of waste areas to help authorities respond quickly.
- Efficient Waste Management: Helps maintain cleaner environments by enabling faster waste detection and reporting.
- 
## Requirements
<!--List the requirements of the project as shown below-->
Hardware Requirements

* Computer/Laptop with minimum 8 GB RAM
* Camera or mobile device to capture images
* Internet connection

Software Requirements

* Python programming language
* Jupyter Notebook / VS Code
* OpenCV for image processing
* TensorFlow or PyTorch for deep learning
* NumPy, Pandas, Matplotlib for data processing and visualization
* Dataset of waste/clean area images

## System Architecture
<!--Embed the system architecture diagram as shown below-->

!<img width="1024" height="1536" alt="SYS DIA" src="https://github.com/user-attachments/assets/53512370-bb19-4ef7-a0c8-145898068339" />

## CODING

# 1. Model.py (AI Model Creation)
from tensorflow import keras
from tensorflow.keras import layers

def createModel(input_shape):
    model = keras.Sequential([
        keras.Input(shape=input_shape),

        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(2, activation="softmax")   # Clean / Dirty
    ])

    return model
# 2. App.py (Flask Backend)
from flask import Flask, request, jsonify
from tensorflow import keras
import cv2
import numpy as np
import os

app = Flask(__name__)
model = keras.models.load_model("model/model.h5")

categories = ["Clean", "Dirty"]
SIZE = 24

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']
    filepath = "uploaded.png"
    file.save(filepath)

    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (SIZE, SIZE)) / 255.0

    prediction = model.predict(np.array(img).reshape(-1, SIZE, SIZE, 1))
    label = categories[np.argmax(prediction)]

    return jsonify({"prediction": label})

if __name__ == "__main__":
    app.run(debug=True)

# 3. index.html (Simple Frontend)
<!DOCTYPE html>
<html>
<head>
<title>Waste Detection</title>
</head>

<body>

<h2>Upload Image</h2>

<input type="file" id="image">
<button onclick="predict()">Check Area</button>

<p id="result"></p>

<script>

function predict(){

let file = document.getElementById("image").files[0]

let formData = new FormData()
formData.append("image", file)

fetch("/predict",{
method:"POST",
body:formData
})
.then(res => res.json())
.then(data => {
document.getElementById("result").innerHTML =
"Result: " + data.prediction
})

}

</script>

</body>
</html>
 



## Results and Impact
<!--Give the results and impact as shown below-->
The system successfully detects and classifies areas as Clean or Dirty using image processing and deep learning techniques.
It helps authorities quickly identify waste locations and improve urban cleanliness through automated reporting
## Articles published / References
1. A. Krizhevsky, I. Sutskever, and G. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks,” Advances in Neural Information Processing Systems, 2012.
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
