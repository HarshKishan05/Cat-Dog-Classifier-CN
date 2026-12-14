# 🐱🐶 Cat-Dog Classifier CNN

A Deep Learning project that classifies images as **Cat or Dog** using a Convolutional Neural Network (CNN). The model is trained using TensorFlow/Keras and deployed as an interactive web application using Streamlit.

🌐 **Live Demo:** [Try the Cat-Dog Classifier](https://cat-dog-classifier-cn-lcrtxctuxofxdem7tyynha.streamlit.app/)

📂 **GitHub Repository:** [Cat-Dog-Classifier-CN](https://github.com/HarshKishan05/Cat-Dog-Classifier-CN)

---

## 📌 Project Overview

This project uses a custom CNN architecture to identify whether an uploaded image contains a cat or a dog.

Users can upload an image through the Streamlit web interface and receive:
- Predicted class: Cat or Dog
- Prediction confidence
- Model-generated probability information, where available

The application loads a previously trained model to make predictions on new images.

## ✨ Features

- 🧠 Custom Convolutional Neural Network (CNN)
- 🐱🐶 Binary image classification
- 🖼️ Image upload and prediction through a web interface
- 📊 Prediction confidence display
- ⚡ TensorFlow/Keras model inference
- 🌐 Interactive Streamlit application
- ☁️ Cloud deployment for online access

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep Learning framework |
| Keras | CNN model development and inference |
| NumPy | Numerical operations |
| Pillow (PIL) | Image loading and preprocessing |
| Streamlit | Web application interface |
| Git & GitHub | Version control and project hosting |

## 🧠 Model Architecture

The project uses a custom CNN with four convolutional blocks and Batch Normalization.

The general image-classification pipeline is:

1. Input image
2. Image resizing and preprocessing
3. Convolutional layers for feature extraction
4. Batch Normalization
5. Pooling layers for spatial dimension reduction
6. Classification layers
7. Binary output for Cat/Dog prediction

**Model input size:** 180 × 180 pixels  
**Input channels:** 3 (RGB)  
**Classification task:** Binary classification  
**Saved model:** `models/cat_dog_classifier_v2.keras`

> Note: The exact layer configuration and final output activation depend on the implementation in `train.py`.

## 📂 Project Structure

```text
Cat-Dog-Classifier-CNN/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    └── cat_dog_classifier_v2.keras
```

The dataset and training output directories are excluded from Git where configured in `.gitignore`.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/HarshKishan05/Cat-Dog-Classifier-CN.git
```

### 2. Navigate to the project directory

```bash
cd Cat-Dog-Classifier-CN
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Use a Python version compatible with the TensorFlow version specified in `requirements.txt`.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 How to Use

1. Open the live demo or run the application locally.
2. Upload an image containing a cat or a dog.
3. Wait for the model to process the image.
4. View the predicted class and confidence score.

For better results, use clear images with the animal visible.

## 🔍 Prediction Example

Example output:

```text
Image           : dog.2000.jpg
Predicted Class : Dog
Confidence      : 98.81%
```

*This is an illustrative example from a local prediction test, not a guarantee of performance on every image.*

## 📈 Model Evaluation

The model is evaluated on validation data during training.

Evaluation metrics may include:
- Validation Accuracy
- Validation Loss

Actual performance depends on the trained model, dataset quality, class distribution, and image characteristics.

## 🔮 Future Improvements

- Improve validation accuracy through model and hyperparameter tuning.
- Add a confusion matrix and classification report.
- Evaluate precision, recall, and F1-score.
- Experiment with transfer learning using pretrained CNN architectures.
- Improve robustness on real-world images.
- Add support for additional animal classes.

## 👨‍💻 Author

**Harsh Kishan**  
B.Tech — Artificial Intelligence and Machine Learning  
Birla Institute of Technology, Patna

GitHub: [HarshKishan05](https://github.com/HarshKishan05)

---

⭐ If you find this project interesting, consider starring the repository!
