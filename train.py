# ============================================================
# IMPORTS — we bring in all tools we need
# ============================================================
import torch                         # PyTorch: the deep learning framework
import torch.nn as nn               # nn = neural network building blocks
import torch.optim as optim         # optim = tools to update model weights
import glob
from torchvision import datasets, transforms, models
# datasets = helps load image folders
# transforms = resize/normalize images
# models = pre-built architectures (we'll build our own though)

from torch.utils.data import DataLoader, random_split
# DataLoader = feeds images to the model in batches
# random_split = splits data into train/validation sets

import matplotlib.pyplot as plt     # for plotting accuracy graphs
from tqdm import tqdm               # shows a nice progress bar
import os

# ============================================================
# STEP 1: CHECK IF GPU IS AVAILABLE
# Your RTX 4070 will be detected here automatically
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Using device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ============================================================
# STEP 2: DEFINE IMAGE TRANSFORMATIONS
# Raw images need to be standardized before feeding to model
# ============================================================
IMG_SIZE = 224   # all images resized to 224x224 pixels
BATCH_SIZE = 64  # process 64 images at a time (fits your 8.6GB VRAM)

# Training transforms: we add random flips/rotations (data augmentation)
# This makes the model more robust by showing it varied versions of each image
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),        # resize to 224x224
    transforms.RandomHorizontalFlip(),              # randomly flip left-right
    transforms.RandomRotation(15),                  # randomly rotate up to 15 degrees
    transforms.ColorJitter(brightness=0.2,          # randomly change brightness
                           contrast=0.2),           # randomly change contrast
    transforms.ToTensor(),                          # convert image to PyTorch tensor
    transforms.Normalize(                           # normalize pixel values
        mean=[0.485, 0.456, 0.406],                 # these are standard ImageNet values
        std=[0.229, 0.224, 0.225]                   # the model expects these
    )
])

# Validation transforms: NO augmentation, just resize + normalize
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================================
# STEP 3: LOAD THE DATASET
# PlantVillage folder structure: data/plantvillage dataset/color/ClassName/image.jpg
# ============================================================
# Auto-find the color folder wherever it is
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
matches = glob.glob(os.path.join(SCRIPT_DIR, "data/**/color"), recursive=True)
if not matches:
    print("❌ Could not find 'color' folder inside ./data/")
    print("   Contents of ./data/:")
    for root, dirs, files in os.walk("./data"):
        level = root.replace("./data", "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        if level > 2:  # don't go too deep
            break
    exit(1)

DATA_PATH = matches[0]
print(f"📂 Found dataset at: {DATA_PATH}")


# ImageFolder automatically reads subfolders as class names
full_dataset = datasets.ImageFolder(DATA_PATH, transform=train_transform)

# How many classes (types of leaves)?
NUM_CLASSES = len(full_dataset.classes)
print(f"\n🌿 Found {NUM_CLASSES} classes (leaf types)")
print(f"📸 Total images: {len(full_dataset)}")
print(f"   Example classes: {full_dataset.classes[:5]}")

# Split: 80% training, 20% validation
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Apply different transforms to val set
val_dataset.dataset.transform = val_transform

# DataLoader: shuffles and batches the data
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)


print(f"\n📦 Training batches: {len(train_loader)}")
print(f"📦 Validation batches: {len(val_loader)}")

# ============================================================
# STEP 4: BUILD THE CNN MODEL FROM SCRATCH
# A CNN = Convolutional Neural Network
# It learns to detect edges → shapes → patterns → disease spots
# ============================================================
class PlantDiseaseNet(nn.Module):
    """
    Our custom CNN model.
    Architecture: 4 convolutional blocks + 2 fully connected layers
    
    Think of it like:
    - Conv layers = eyes that learn to see features in leaves
    - Pooling = summarizing what was seen
    - Linear layers = brain that makes the final decision
    """
    
    def __init__(self, num_classes):
        super(PlantDiseaseNet, self).__init__()
        
        # Block 1: Input (3 color channels) → 32 feature maps
        # After this: image is 112x112 with 32 channels
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 3 in, 32 out, 3x3 filter
            nn.BatchNorm2d(32),                           # normalize outputs (trains faster)
            nn.ReLU(inplace=True),                        # ReLU: keep positive values, zero out negatives
            nn.MaxPool2d(2, 2)                            # shrink image by half (224→112)
        )
        
        # Block 2: 32 → 64 feature maps
        # After this: image is 56x56 with 64 channels
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)                            # 112 → 56
        )
        
        # Block 3: 64 → 128 feature maps
        # After this: image is 28x28 with 128 channels
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)                            # 56 → 28
        )
        
        # Block 4: 128 → 256 feature maps
        # After this: image is 14x14 with 256 channels
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)                            # 28 → 14
        )
        
        # Global Average Pooling: collapse 14x14 → 1x1 per channel
        # This reduces 256*14*14 = 50,176 to just 256 values
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Dropout: randomly turns off 50% of neurons during training
        # This prevents overfitting (memorizing instead of learning)
        self.dropout = nn.Dropout(0.5)
        
        # Fully connected layers: make the final prediction
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),         # 256 → 512
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)  # 512 → number of disease classes
        )
    
    def forward(self, x):
        """This defines how data flows through the network"""
        x = self.block1(x)       # extract basic features
        x = self.block2(x)       # extract medium features
        x = self.block3(x)       # extract complex features
        x = self.block4(x)       # extract high-level features
        x = self.gap(x)          # global average pooling
        x = x.view(x.size(0), -1)  # flatten to 1D vector
        x = self.dropout(x)
        x = self.classifier(x)   # final prediction
        return x

# Create the model and move it to your GPU
model = PlantDiseaseNet(num_classes=NUM_CLASSES).to(device)
print(f"\n🧠 Model created with {NUM_CLASSES} output classes")
total_params = sum(p.numel() for p in model.parameters())
print(f"   Total parameters: {total_params:,}")

# ============================================================
# STEP 5: SET UP TRAINING TOOLS
# ============================================================

# Loss function: measures how wrong the model is
# CrossEntropy is standard for classification tasks
criterion = nn.CrossEntropyLoss()

# Optimizer: updates model weights to reduce the loss
# Adam is a smart optimizer that adjusts learning rates automatically
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Learning rate scheduler: reduces learning rate over time
# This helps the model fine-tune itself as it gets better
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
# Every 5 epochs, multiply learning rate by 0.5

# ============================================================
# STEP 6: TRAINING LOOP
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer):
    """Train for one full pass through the training data"""
    model.train()  # set model to training mode (enables dropout, etc.)
    total_loss = 0
    correct = 0
    total = 0
    
    # tqdm shows a progress bar
    loop = tqdm(loader, desc="Training", leave=False)
    for images, labels in loop:
        # Move data to GPU
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass: run images through model
        outputs = model(images)
        
        # Calculate loss (how wrong are we?)
        loss = criterion(outputs, labels)
        
        # Backward pass: calculate gradients
        optimizer.zero_grad()  # clear previous gradients
        loss.backward()        # compute new gradients
        optimizer.step()       # update weights
        
        # Track accuracy
        _, predicted = outputs.max(1)  # get class with highest score
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        total_loss += loss.item()
        
        # Update progress bar
        loop.set_postfix(loss=f"{loss.item():.3f}", acc=f"{100.*correct/total:.1f}%")
    
    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, criterion):
    """Evaluate on validation data (no weight updates)"""
    model.eval()  # set to evaluation mode (disables dropout)
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():  # don't compute gradients (saves memory + speed)
        loop = tqdm(loader, desc="Validating", leave=False)
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            total_loss += loss.item()
    
    return total_loss / len(loader), 100. * correct / total


# ============================================================
# STEP 7: RUN TRAINING
# ============================================================
EPOCHS = 15  # train for 15 full passes over the data

train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_acc = 0

print("\n🚀 Starting training...\n")
if __name__ == '__main__':

    EPOCHS = 15

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0

    print("\n🚀 Starting training...\n")
    for epoch in range(EPOCHS):
        print(f"Epoch [{epoch+1}/{EPOCHS}]")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc     = evaluate(model, val_loader, criterion)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"  Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f}  |  Val   Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': full_dataset.classes,
                'num_classes': NUM_CLASSES
            }, 'best_model.pth')
            print(f"  ✅ New best model saved! (val_acc={val_acc:.2f}%)")
        print()

    print(f"\n🎉 Training complete! Best validation accuracy: {best_val_acc:.2f}%")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label='Train Loss', color='blue')
    ax1.plot(val_losses, label='Val Loss', color='orange')
    ax1.set_title('Loss over Epochs')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax2.plot(train_accs, label='Train Accuracy', color='blue')
    ax2.plot(val_accs, label='Val Accuracy', color='orange')
    ax2.set_title('Accuracy over Epochs')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.show()
    print("📊 Training curves saved to training_curves.png")

print(f"\n🎉 Training complete! Best validation accuracy: {best_val_acc:.2f}%")

# ============================================================
# STEP 8: PLOT TRAINING CURVES
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='Train Loss', color='blue')
ax1.plot(val_losses, label='Val Loss', color='orange')
ax1.set_title('Loss over Epochs')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2.plot(train_accs, label='Train Accuracy', color='blue')
ax2.plot(val_accs, label='Val Accuracy', color='orange')
ax2.set_title('Accuracy over Epochs')
ax2.set_xlabel('Epoch')
ax2.legend()

plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()
print("📊 Training curves saved to training_curves.png")