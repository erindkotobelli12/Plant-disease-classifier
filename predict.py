import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# LOAD CLASS NAMES
with open(os.path.join(BASE_DIR, "class_names.json"), encoding="utf-8") as f:
    class_names = json.load(f)

num_classes = len(class_names)


# REBUILD YOUR CNN ARCHITECTURE
def make_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )

class PlantCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(3,   32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(nn.Conv2d(32,  64,  3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.block4 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.mean(dim=[2, 3])
        return self.classifier(x)

# LOAD WEIGHTS INTO MODEL
checkpoint = torch.load(os.path.join(BASE_DIR, "best_model.pth"), map_location="cpu")
model = PlantCNN(num_classes)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✅ Model loaded | {num_classes} classes | Best acc: {checkpoint['val_acc']:.2f}%")


# PREPROCESS
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# PREDICT
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = probabilities.max(0)

    disease = class_names[predicted_idx.item()]
    print(f"\n🌿 Image     : {image_path}")
    print(f"   Disease   : {disease}")
    print(f"   Confidence: {confidence.item() * 100:.1f}%")

    top3 = probabilities.topk(3)
    print(f"\n   Top 3 predictions:")
    for prob, idx in zip(top3.values, top3.indices):
        print(f"   - {class_names[idx.item()]:<45} {prob.item()*100:.1f}%")


# CHANGE THIS TO YOUR IMAGE PATH
predict("C:\\Users\\I.C.T\\OneDrive\\Desktop\\learningAI\\plant-disease-classifier\\image.JPG")