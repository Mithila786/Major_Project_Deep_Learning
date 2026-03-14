import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

device = torch.device("cpu")

# Binary Classes
binary_classes = ['Benign', 'Malignant']

# Multiclass Classes
multi_classes = [
'adenosis',
'ductal_carcinoma',
'fibroadenoma',
'lobular_carcinoma',
'mucinous_carcinoma',
'papillary_carcinoma',
'phyllodes_tumor',
'tubular_adenoma'
]

transform = transforms.Compose([
transforms.Resize((224,224)),
transforms.ToTensor()
])


def load_models():

    binary_model = models.resnet18(weights=None)
    binary_model.fc = nn.Linear(binary_model.fc.in_features,2)
    binary_model.load_state_dict(torch.load("models/binary_model.pth",map_location=device))
    binary_model.eval()

    multi_model = models.resnet18(weights=None)
    multi_model.fc = nn.Linear(multi_model.fc.in_features,8)
    multi_model.load_state_dict(torch.load("models/multiclass_model.pth",map_location=device))
    multi_model.eval()

    return binary_model,multi_model


binary_model,multi_model = load_models()


def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    # Binary Prediction
    with torch.no_grad():

        output = binary_model(image)
        prob = torch.softmax(output,1)

        confidence, pred = torch.max(prob,1)

        binary_label = binary_classes[pred.item()]
        binary_prob = round(confidence.item()*100,2)

    multi_label = ""
    multi_prob = 0

    if binary_label == "Malignant":

        with torch.no_grad():

            output = multi_model(image)
            prob = torch.softmax(output,1)

            confidence,pred = torch.max(prob,1)

            multi_label = multi_classes[pred.item()]
            multi_prob = round(confidence.item()*100,2)

    return binary_label,binary_prob,multi_label,multi_prob