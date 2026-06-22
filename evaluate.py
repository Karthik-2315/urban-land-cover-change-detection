"""
evaluate.py
Evaluates the model on the full test set and reports metrics.
Usage: python evaluate.py
"""
import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
from siamese_aunet import SiameseAUNet


#  CONFIG
TEST_DIR       = "data/LEVIR/test"
CHECKPOINT     = "models/checkpoints/best_model_v4.pth"
THRESHOLD_FILE = "models/checkpoints/optimal_threshold.txt"
IMG_SIZE       = 256
SAVE_DIR       = "outputs/evaluation"
os.makedirs(SAVE_DIR, exist_ok=True)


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
print(f"Checkpoint : {CHECKPOINT}\n")

model = SiameseAUNet().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
print("Model loaded!\n")


#  TRANSFORMS
transform_img = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std= [0.229, 0.224, 0.225])
])
transform_mask = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor()
])


#  EVALUATE ALL TEST IMAGES
files    = sorted(os.listdir(os.path.join(TEST_DIR, "A")))
total_TP = total_FP = total_FN = total_TN = 0

print(f"Evaluating {len(files)} test images...\n")

for i, fname in enumerate(files):
    imgA = Image.open(os.path.join(
        TEST_DIR, "A",     fname)).convert("RGB")
    imgB = Image.open(os.path.join(
        TEST_DIR, "B",     fname)).convert("RGB")
    mask = Image.open(os.path.join(
        TEST_DIR, "label", fname)).convert("L")

    A  = transform_img(imgA).unsqueeze(0).to(device)
    B  = transform_img(imgB).unsqueeze(0).to(device)
    y  = transform_mask(mask)

    with torch.no_grad():
        logits = model(A, B)
        pred   = (torch.sigmoid(logits) > THRESHOLD
                  ).float().squeeze().cpu()

    gt = (y.squeeze() > 0.5).float()

    TP = (pred * gt).sum().item()
    FP = (pred * (1 - gt)).sum().item()
    FN = ((1 - pred) * gt).sum().item()
    TN = ((1 - pred) * (1 - gt)).sum().item()

    total_TP += TP
    total_FP += FP
    total_FN += FN
    total_TN += TN

    # Save visual comparison for first 5 images
    if i < 5:
        pred_np = pred.numpy()
        gt_np   = gt.numpy()

        cmap = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        cmap[(pred_np==1)&(gt_np==1)] = [0,   200, 0  ]  # TP green
        cmap[(pred_np==1)&(gt_np==0)] = [255, 0,   0  ]  # FP red
        cmap[(pred_np==0)&(gt_np==1)] = [0,   0,   255]  # FN blue
        cmap[(pred_np==0)&(gt_np==0)] = [0,   0,   0  ]  # TN black

        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        fig.suptitle(
            f"Image: {fname}  |  Threshold: {THRESHOLD}",
            fontsize=11)

        for ax, im, title in zip(axes,
            [np.array(imgA.resize((IMG_SIZE, IMG_SIZE))),
             np.array(imgB.resize((IMG_SIZE, IMG_SIZE))),
             gt_np, pred_np, cmap],
            ["Time 1 (A)", "Time 2 (B)",
             "Ground Truth", "Prediction",
             "Green=TP  Red=FP  Blue=FN"]):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(
            os.path.join(SAVE_DIR, f"eval_{i+1}_{fname}"),
            dpi=100, bbox_inches="tight")
        plt.close()
        print(f"  Saved eval image {i+1}/5")


#  OVERALL METRICS
s         = 1e-7
precision = total_TP / (total_TP + total_FP + s)
recall    = total_TP / (total_TP + total_FN + s)
f1        = 2 * precision * recall / (precision + recall + s)
dice      = 2 * total_TP / (2*total_TP + total_FP + total_FN + s)
iou       = total_TP / (total_TP + total_FP + total_FN + s)
accuracy  = (total_TP + total_TN) / \
            (total_TP + total_TN + total_FP + total_FN + s)

print("\n" + "="*52)
print("        OVERALL TEST SET RESULTS")
print("="*52)
print(f"  Total images  : {len(files)}")
print(f"  Threshold     : {THRESHOLD}")
print(f"  Pixel Accuracy: {accuracy*100:.2f}%")
print(f"  Precision     : {precision:.4f}")
print(f"  Recall        : {recall:.4f}")
print(f"  F1 Score      : {f1:.4f}")
print(f"  Dice Score    : {dice:.4f}")
print(f"  IoU Score     : {iou:.4f}")
print("="*52)
print(f"\n  TP={int(total_TP):>8}   FP={int(total_FP):>8}")
print(f"  FN={int(total_FN):>8}   TN={int(total_TN):>8}")
print(f"\nVisuals saved to: {SAVE_DIR}/")