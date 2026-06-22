"""
test.py
Tests the model on a pair of images and saves a change map.
Usage: python test.py
"""
import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
from siamese_aunet import SiameseAUNet


#  CONFIG
IMG_A          = "data/LEVIR/test/A/test_1.png"
IMG_B          = "data/LEVIR/test/B/test_1.png"
CHECKPOINT     = "models/checkpoints/best_model_v4.pth"
THRESHOLD_FILE = "models/checkpoints/optimal_threshold.txt"
IMG_SIZE       = 256
OUTPUT_DIR     = "outputs"


#  LOAD THRESHOLD
if os.path.exists(THRESHOLD_FILE):
    with open(THRESHOLD_FILE) as f:
        THRESHOLD = float(f.read().strip())
    print(f"Threshold  : {THRESHOLD} (from {THRESHOLD_FILE})")
else:
    THRESHOLD = 0.5
    print(f"Threshold  : {THRESHOLD} (default)")


#  LOAD MODEL
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device     : {device}")
print(f"Image A    : {IMG_A}")
print(f"Image B    : {IMG_B}\n")

model = SiameseAUNet().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
print("Model loaded!")


#  PREPROCESS
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std= [0.229, 0.224, 0.225])
])

imgA = Image.open(IMG_A).convert("RGB")
imgB = Image.open(IMG_B).convert("RGB")

A = transform(imgA).unsqueeze(0).to(device)
B = transform(imgB).unsqueeze(0).to(device)


#  PREDICT
with torch.no_grad():
    logits = model(A, B)
    prob   = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask   = (prob > THRESHOLD).astype(np.uint8)

changed = mask.sum()
total   = mask.size
print(f"\nChanged pixels : {changed} / {total} "
      f"({100 * changed / total:.2f}%)")


#  VISUALIZE AND SAVE
os.makedirs(OUTPUT_DIR, exist_ok=True)

imgA_disp = imgA.resize((IMG_SIZE, IMG_SIZE))
imgB_disp = imgB.resize((IMG_SIZE, IMG_SIZE))

# Red overlay on Time2
imgB_arr         = np.array(imgB_disp, dtype=np.uint8).copy()
overlay          = imgB_arr.copy()
overlay[mask==1] = [255, 0, 0]
blended          = (0.6 * imgB_arr + 0.4 * overlay).astype(np.uint8)

# Binary change map (white=changed, black=unchanged)
change_map      = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
change_map[mask==1] = [255, 255, 255]

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
fig.suptitle(
    f"Siamese AUNet — Change Detection  |  Threshold: {THRESHOLD}",
    fontsize=13)

axes[0].imshow(imgA_disp)
axes[0].set_title("Time 1 (Before)")
axes[0].axis("off")

axes[1].imshow(imgB_disp)
axes[1].set_title("Time 2 (After)")
axes[1].axis("off")

axes[2].imshow(change_map)
axes[2].set_title("Change Map\n(White = Changed)")
axes[2].axis("off")

axes[3].imshow(blended)
axes[3].set_title("Overlay on Time 2\n(Red = Changed)")
axes[3].axis("off")

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, "change_map.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"Change map saved : {output_path}")
print("Done! ")