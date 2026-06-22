import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.tensorboard import SummaryWriter

from models.siamese_aunet import SiameseAUNet, BCEDiceIoULoss


#  CONFIG
DATA_ROOT   = "data/LEVIR/train"
VAL_ROOT    = "data/LEVIR/val"
EPOCHS      = 30
BATCH_SIZE  = 8
ACCUM_STEPS = 4        # effective batch = 8
LR          = 5e-5
IMG_SIZE    = 256
CHECKPOINT  = "checkpoints/best_model_v4.pth"   
LOG_DIR     = "logs"

# Threshold used during training validation
# After training, a sweep will find the optimal value automatically
THRESHOLD   = 0.5


#  DATASET
class LEVIRDataset(Dataset):
    def __init__(self, root, augment=False):
        self.root    = root
        self.augment = augment
        self.files   = sorted(os.listdir(os.path.join(root, "A")))
        self.resize     = T.Resize((IMG_SIZE, IMG_SIZE))
        self.to_tensor  = T.ToTensor()
        self.normalize  = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std= [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        imgA = Image.open(os.path.join(
            self.root, "A", name)).convert("RGB")
        imgB = Image.open(os.path.join(
            self.root, "B", name)).convert("RGB")
        mask = Image.open(os.path.join(
            self.root, "label", name)).convert("L")

        imgA = self.resize(imgA)
        imgB = self.resize(imgB)
        mask = self.resize(mask)

        if self.augment:
            if random.random() > 0.5:
                imgA = TF.hflip(imgA)
                imgB = TF.hflip(imgB)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                imgA = TF.vflip(imgA)
                imgB = TF.vflip(imgB)
                mask = TF.vflip(mask)
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                imgA = TF.rotate(imgA, angle)
                imgB = TF.rotate(imgB, angle)
                mask = TF.rotate(mask, angle)
            if random.random() > 0.5:
                factor = random.uniform(0.8, 1.2)
                imgA   = TF.adjust_brightness(imgA, factor)
                imgB   = TF.adjust_brightness(imgB, factor)
            if random.random() > 0.5:
                factor = random.uniform(0.8, 1.2)
                imgA   = TF.adjust_contrast(imgA, factor)
                imgB   = TF.adjust_contrast(imgB, factor)

        imgA = self.normalize(self.to_tensor(imgA))
        imgB = self.normalize(self.to_tensor(imgB))
        mask = self.to_tensor(mask)
        return imgA, imgB, mask


#  METRICS
def compute_metrics(pred_logits, target, threshold=THRESHOLD):
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    TP = (pred * target).sum()
    FP = (pred * (1 - target)).sum()
    FN = ((1 - pred) * target).sum()
    precision = TP / (TP + FP + 1e-7)
    recall    = TP / (TP + FN + 1e-7)
    f1        = 2 * precision * recall / (precision + recall + 1e-7)
    iou       = TP / (TP + FP + FN + 1e-7)
    return precision.item(), recall.item(), f1.item(), iou.item()


#  THRESHOLD SWEEP  (runs after training)
def threshold_sweep(model, val_loader, device, thresholds=None):
    """
    Collect all val logits once, then evaluate at multiple thresholds.
    No retraining needed — only inference is repeated per threshold.
    Returns the threshold with the best F1.
    """
    if thresholds is None:
        thresholds = [round(t / 100, 2) for t in range(30, 92, 5)]

    print("\n" + "=" * 58)
    print("  THRESHOLD SWEEP  (val set)")
    print("=" * 58)

    # Collect logits & targets once
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for A, B, y in val_loader:
            out = model(A.to(device), B.to(device))
            all_logits.append(out.cpu())
            all_targets.append(y.cpu())

    logits  = torch.cat(all_logits)
    targets = torch.cat(all_targets)

    print(f"  {'Threshold':>9} {'Precision':>10} {'Recall':>8} "
          f"{'F1':>8} {'IoU':>8}")
    print("  " + "-" * 48)

    best_f1, best_thresh = 0.0, THRESHOLD
    best_row = {}

    for t in thresholds:
        pred = (torch.sigmoid(logits) > t).float()
        TP   = (pred * targets).sum()
        FP   = (pred * (1 - targets)).sum()
        FN   = ((1 - pred) * targets).sum()
        prec = (TP / (TP + FP + 1e-7)).item()
        rec  = (TP / (TP + FN + 1e-7)).item()
        f1   = (2 * prec * rec / (prec + rec + 1e-7))
        iou  = (TP / (TP + FP + FN + 1e-7)).item()

        marker = "  <-- best" if f1 > best_f1 else ""
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
            best_row = dict(prec=prec, rec=rec, f1=f1, iou=iou)

        print(f"  {t:>9.2f} {prec:>10.4f} {rec:>8.4f} "
              f"{f1:>8.4f} {iou:>8.4f}{marker}")

    print("=" * 58)
    print(f"  Best threshold : {best_thresh:.2f}")
    print(f"  Best F1        : {best_row['f1']:.4f}")
    print(f"  Precision      : {best_row['prec']:.4f}")
    print(f"  Recall         : {best_row['rec']:.4f}")
    print(f"  IoU            : {best_row['iou']:.4f}")
    print("=" * 58)
    print(f"\n   Set THRESHOLD = {best_thresh:.2f} in predict.py / evaluate.py\n")

    return best_thresh


#  SETUP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device    : {device}")
print(f"Image size      : {IMG_SIZE}x{IMG_SIZE}")
print(f"Epochs          : {EPOCHS}")
print(f"Effective batch : {BATCH_SIZE * ACCUM_STEPS}")
print(f"Threshold (val) : {THRESHOLD}\n")

os.makedirs(LOG_DIR,       exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

writer    = SummaryWriter(log_dir=LOG_DIR)
model     = SiameseAUNet().to(device)
model.load_state_dict(torch.load("checkpoints/best_model_v3.pth",
                                  map_location=device))
criterion = BCEDiceIoULoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                             weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-6)

train_loader = DataLoader(
    LEVIRDataset(DATA_ROOT, augment=True),
    batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(
    LEVIRDataset(VAL_ROOT,  augment=False),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train samples : {len(train_loader.dataset)}")
print(f"Val samples   : {len(val_loader.dataset)}\n")


#  TRAINING LOOP
best_f1 = 0.0

for epoch in range(1, EPOCHS + 1):

    # ── Train ──
    model.train()
    train_loss = 0.0
    optimizer.zero_grad()

    for step, (A, B, y) in enumerate(train_loader):
        A, B, y = A.to(device), B.to(device), y.to(device)

        out  = model(A, B)
        loss = criterion(out, y) / ACCUM_STEPS

        if torch.isnan(loss):
            print(f"  NaN detected at step {step}, skipping")
            optimizer.zero_grad()
            continue

        loss.backward()
        train_loss += loss.item() * ACCUM_STEPS

        if (step + 1) % ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

    train_loss /= len(train_loader)
    scheduler.step()

    # ── Validate ──
    model.eval()
    val_loss = 0.0
    val_prec = val_rec = val_f1 = val_iou = 0.0

    with torch.no_grad():
        for A, B, y in val_loader:
            A, B, y = A.to(device), B.to(device), y.to(device)
            out  = model(A, B)
            loss = criterion(out, y)
            if not torch.isnan(loss):
                val_loss += loss.item()
            p, r, f, iou = compute_metrics(out, y)
            val_prec += p
            val_rec  += r
            val_f1   += f
            val_iou  += iou

    n        = len(val_loader)
    val_loss /= n
    val_prec /= n
    val_rec  /= n
    val_f1   /= n
    val_iou  /= n

    # TensorBoard 
    writer.add_scalar("Loss/train",        train_loss, epoch)
    writer.add_scalar("Loss/val",          val_loss,   epoch)
    writer.add_scalar("Metrics/F1",        val_f1,     epoch)
    writer.add_scalar("Metrics/Precision", val_prec,   epoch)
    writer.add_scalar("Metrics/Recall",    val_rec,    epoch)
    writer.add_scalar("Metrics/IoU",       val_iou,    epoch)
    writer.add_scalar("LR",
                      optimizer.param_groups[0]['lr'], epoch)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train: {train_loss:.4f} | "
          f"Val: {val_loss:.4f} | "
          f"F1: {val_f1:.4f} | "
          f"IoU: {val_iou:.4f} | "
          f"Prec: {val_prec:.4f} | "
          f"Rec: {val_rec:.4f}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), CHECKPOINT)
        print(f"  Best model saved! (F1={best_f1:.4f})")

writer.close()
print(f"\nTraining complete! Best F1: {best_f1:.4f}")


#  POST-TRAINING THRESHOLD SWEEP
#  Loads the best saved checkpoint and sweeps
#  thresholds on the val set — no retraining.
print("\nLoading best checkpoint for threshold sweep...")
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))

optimal_threshold = threshold_sweep(model, val_loader, device)

# Save optimal threshold to a small text file for predict.py / evaluate.py to read
with open("checkpoints/optimal_threshold.txt", "w") as f:
    f.write(str(optimal_threshold))
print(f"Optimal threshold saved to checkpoints/optimal_threshold.txt")