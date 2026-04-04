import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import os

device = torch.device("cpu")

# ---------------- CLASSES ----------------

binary_classes = ['Benign', 'Malignant']

multi_classes = [
'adenosis','ductal_carcinoma','fibroadenoma','lobular_carcinoma',
'mucinous_carcinoma','papillary_carcinoma','phyllodes_tumor','tubular_adenoma'
]

# ---------------- TRANSFORM ----------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ---------------- LOAD MODELS ----------------

def load_models():

    binary_model = models.resnet18(weights=None)
    binary_model.fc = nn.Linear(binary_model.fc.in_features,2)
    binary_model.load_state_dict(torch.load("models/binary_model.pth", map_location=device))
    binary_model.eval()

    multi_model = models.resnet18(weights=None)
    multi_model.fc = nn.Linear(multi_model.fc.in_features,8)
    multi_model.load_state_dict(torch.load("models/multiclass_model.pth", map_location=device))
    multi_model.eval()

    return binary_model, multi_model

binary_model, multi_model = load_models()

# ---------------- GRAD-CAM ----------------

def generate_gradcam(model, image_tensor, target_class):

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.layer4

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor)
    class_score = output[0, target_class]

    model.zero_grad()
    class_score.backward()

    grads = gradients[0]
    acts = activations[0]

    weights = torch.mean(grads, dim=(2,3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1).squeeze()

    cam = torch.relu(cam)
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    cam = cam.detach().numpy()

    fh.remove()
    bh.remove()

    return cam

# ---------------- PREDICT FUNCTION ----------------

def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    # -------- BINARY PREDICTION --------
    with torch.no_grad():
        output_bin = binary_model(image_tensor)
        prob_bin = torch.softmax(output_bin,1)
        conf_bin, pred_bin = torch.max(prob_bin,1)

        binary_label = binary_classes[pred_bin.item()]
        binary_prob = round(conf_bin.item()*100,2)

    # -------- MULTICLASS (ALWAYS RUN) --------
    with torch.no_grad():
        output_multi = multi_model(image_tensor)
        prob_multi = torch.softmax(output_multi,1)
        conf_multi, pred_multi = torch.max(prob_multi,1)

        multi_label = multi_classes[pred_multi.item()]
        multi_prob = round(conf_multi.item()*100,2)

    # -------- GRAD-CAM (USE BINARY CLASS) --------
    cam = generate_gradcam(binary_model, image_tensor, pred_bin.item())

    original = cv2.imread(image_path)
    original = cv2.resize(original, (224,224))

    heatmap = cv2.resize(cam, (224,224))
    heatmap = np.uint8(255 * heatmap)

    filename = os.path.basename(image_path)

    # 1️⃣ JET
    h1 = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    o1 = cv2.addWeighted(original, 0.6, h1, 0.4, 0)
    p1 = os.path.join("static/uploads", "g1_"+filename)
    cv2.imwrite(p1, o1)

    # 2️⃣ HOT
    h2 = cv2.applyColorMap(heatmap, cv2.COLORMAP_HOT)
    o2 = cv2.addWeighted(original, 0.6, h2, 0.4, 0)
    p2 = os.path.join("static/uploads", "g2_"+filename)
    cv2.imwrite(p2, o2)

    # 3️⃣ TURBO
    h3 = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
    o3 = cv2.addWeighted(original, 0.5, h3, 0.5, 0)
    p3 = os.path.join("static/uploads", "g3_"+filename)
    cv2.imwrite(p3, o3)

    return binary_label, multi_label, multi_prob, p1, p2, p3