import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from utils import SkinDataset, get_transforms, get_model, DATA_DIR, MODEL_DIR, NUM_FOLDS, NUM_CLASSES, DEVICE, MODEL_NAMES

def evaluate_final_confusion_matrix(model_name):
    print(f"📊 Evaluating Final Confusion Matrix for {model_name.upper()}")
    dataset = SkinDataset(DATA_DIR, transform=get_transforms())
    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    all_preds, all_labels = [], []

    # At the start
    print(f"Using data from: {DATA_DIR}")
    print(f"Using model from: {MODEL_DIR}")
    print(f"Total images in dataset: {len(dataset)}")

    # Just before confusion matrix
    print(f"Total predictions collected: {len(all_preds)}")
    print(f"Expected: around {len(dataset)} if done correctly")


    for fold, (_, val_idx) in enumerate(kf.split(dataset)):
        print(f"🔍 Evaluating Fold {fold+1}/{NUM_FOLDS}")
        val_subset = Subset(dataset, val_idx)
        val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

        model = get_model(model_name).to(DEVICE)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"{model_name}_fold{fold}.pth")))
        model.eval()

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = outputs.argmax(dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

    # Final confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(NUM_CLASSES)))

    plt.figure(figsize=(8, 6))
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"Final Confusion Matrix - {model_name.upper()} (All Folds)")
    plt.savefig(os.path.join(MODEL_DIR, f"{model_name}_final_confusion_matrix.png"))
    plt.close()
    print(f"✅ Saved final confusion matrix to {MODEL_DIR}/{model_name}_test_confusion_matrix.png")

# ========== RUN FOR ALL MODELS ==========
if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        evaluate_final_confusion_matrix(model_name)