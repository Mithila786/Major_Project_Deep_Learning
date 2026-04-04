Deep Learning Framework for Early Stage Cancer Detection using Histopathology Images
Project Overview

This project presents a deep learning-based framework for early-stage breast cancer detection using histopathology images. The system is designed to automatically analyze microscopic tissue images and classify them into benign and malignant categories, along with multiple cancer subtypes.

The framework integrates Convolutional Neural Networks (CNN) with advanced techniques such as hybrid modeling and Grad-CAM visualization to improve accuracy and interpretability. A Flask-based web application is developed to provide real-time predictions through an interactive user interface.

Objectives
Detect breast cancer from histopathology images
Classify images into benign and malignant categories
Identify multiple cancer subtypes
Improve early-stage detection accuracy
Provide explainable AI using Grad-CAM
Develop a user-friendly web application
Technologies Used

Programming Language:
Python

Deep Learning Frameworks:
PyTorch, Torchvision

Libraries:
NumPy, OpenCV, Pillow, Matplotlib, Scikit-learn

Web Framework:
Flask

Database:
SQLite

Tools:
Jupyter Notebook, Visual Studio Code / PyCharm

System Architecture

The system follows a structured deep learning pipeline:

Image Acquisition
Image Preprocessing
Patch Extraction
Feature Extraction using CNN
Tumor Region Identification
Classification (Binary and Multiclass)
Grad-CAM Visualization
Result Display through Web Interface
Features
Binary Classification (Benign / Malignant)
Multiclass Classification (8 cancer subtypes)
Grad-CAM Visualization for interpretability
Secure Login and Signup system
User Dashboard
Real-time image prediction
Training accuracy and loss visualization
Database storage for user and prediction data
Dataset

The system uses histopathology image datasets such as BreakHis or custom datasets.

Classes:

Binary: Benign, Malignant
Multiclass:
Adenosis, Ductal Carcinoma, Fibroadenoma, Lobular Carcinoma,
Mucinous Carcinoma, Papillary Carcinoma, Phyllodes Tumor, Tubular Adenoma
Model Training

Binary Model:

Architecture: ResNet18
Epochs: 20

Multiclass Model:

Architecture: ResNet18
Epochs: 25

Training Parameters:

Image Size: 224 × 224
Batch Size: 32
Optimizer: Adam
Learning Rate: 0.0001
Loss Function: CrossEntropy Loss
Prediction Workflow
Upload histopathology image
Apply preprocessing
Perform binary classification
Perform multiclass classification
Generate Grad-CAM visualization
Display prediction results with confidence score
Model Performance

The model achieves high accuracy with strong precision and recall values. It effectively classifies both benign and malignant tissues and accurately identifies cancer subtypes, reducing false predictions.

Web Application

The Flask-based web application includes:

Login and Signup pages
Dashboard interface
Image upload page
Summary page
Detection and prediction module
Result display with confidence scores
Grad-CAM visualization output
How to Run the Project
Clone the repository
Install required libraries
Train the models (binary and multiclass)
Run the Flask application
Open the application in a web browser
Future Enhancements
Integration of advanced transformer-based models
Cloud deployment for scalability
Mobile application support
Multi-modal data integration
Automated report generation
