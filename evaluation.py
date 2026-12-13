import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm


def get_metrics(model, dataloader, model_name, class_names, device, save_fig=True):
    model.eval()
    model.to(device)
    true_labels = []
    pred_labels = []

    with torch.inference_mode():
        for images, labels in tqdm(dataloader):
            images = images.to(device)
            logits = model(images).cpu()
            pred_labels.extend(logits.argmax(dim=1).tolist())
            true_labels.extend(labels.tolist())

    # Overall metrics
    f1 = f1_score(true_labels, pred_labels, average="macro")
    recall = recall_score(true_labels, pred_labels, average="macro")
    precision = precision_score(true_labels, pred_labels, average="macro")

    print("\n******************************************************")
    print("Overall classification metrics")
    print(f"F1 score: {f1:.4f}")
    print(f"Recall score: {recall:.4f}")
    print(f"Precision score: {precision:.4f}")
    print("******************************************************")

    # Per-class metrics
    report = classification_report(
        true_labels,
        pred_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    df_report = pd.DataFrame(report).transpose()

    print("\nPer-class classification metrics")
    print(df_report.loc[class_names, ["precision", "recall", "f1-score", "support"]])
    print("\nComplete classification report")
    print(df_report)

    # Confusion matrix
    conf_matrix = confusion_matrix(
        true_labels,
        pred_labels,
        normalize="true",
    )
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        conf_matrix,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.tight_layout()
    if save_fig:
        plt.savefig(f"confusion_matrix_{model_name}.png")
    plt.show()

    return pred_labels, true_labels, df_report
