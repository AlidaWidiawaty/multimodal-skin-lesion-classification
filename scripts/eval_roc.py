import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from utils import SkinDataset, get_transforms, get_model, DATA_DIR, MODEL_DIR, NUM_FOLDS, NUM_CLASSES, DEVICE, MODEL_NAMES

def evaluate_final_auc(model_name):
    print(f"📈 Evaluating Final AUC-ROC for {model_name.upper()}")

    dataset = SkinDataset(DATA_DIR, transform=get_transforms())
    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)

    all_probs = []
    all_labels = []

    for fold, (_, val_idx) in enumerate(kf.split(dataset)):
        print(f"🔍 Evaluating Fold {fold+1}/{NUM_FOLDS}")
        val_subset = Subset(dataset, val_idx)
        val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

        model = get_model(model_name).to(DEVICE)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"{model_name}_fold{fold}.pth")))
        model.eval()

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                outputs = model(images)  # shape: (batch_size, num_classes)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                labels = labels.cpu().numpy()

                all_probs.append(probs)
                all_labels.append(labels)

    # Concatenate all folds
    all_probs = np.concatenate(all_probs, axis=0)              # shape: (num_samples, num_classes)
    all_labels = np.concatenate(all_labels, axis=0)            # shape: (num_samples,)
    all_labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))  # shape: (num_samples, num_classes)

    # Plot ROC curve for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(NUM_CLASSES):
        fpr[i], tpr[i], _ = roc_curve(all_labels_bin[:, i], all_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(all_labels_bin.ravel(), all_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Plotting
    plt.figure(figsize=(10, 8))
    for i in range(NUM_CLASSES):
        plt.plot(fpr[i], tpr[i], label=f"Class {i} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.5)")
    plt.plot(fpr["micro"], tpr["micro"], color="black", linestyle="--", label=f"Micro-average (AUC = {roc_auc['micro']:.2f})")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name.upper()} (All Folds)")
    plt.legend(loc="lower right")
    save_path = os.path.join(MODEL_DIR, f"{model_name}_roc_auc.png")
    plt.savefig(save_path)
    plt.close()

    print(f"✅ Saved AUC-ROC graph to {save_path}")


# ========== RUN FOR ALL MODELS ==========
if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        evaluate_final_auc(model_name)