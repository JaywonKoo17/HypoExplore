"""
Training and evaluation utilities for MedMNIST classification.

Provides train() and evaluate() functions compatible with the CIFAR-10 pipeline.
Reports both accuracy and AUC (standard for medical imaging benchmarks).
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score
import numpy as np


def train(
    model,
    train_loader,
    val_loader,
    test_loader,
    config,
    num_classes: int,
):
    """
    Train a model on MedMNIST.

    Args:
        model: PyTorch model (on GPU)
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        test_loader: Test DataLoader
        config: Config object with hyperparameters
        num_classes: Number of classes in dataset

    Returns:
        dict: Training history
    """
    model.train()

    criterion = nn.CrossEntropyLoss(label_smoothing=getattr(config, "label_smoothing", 0.1))

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=getattr(config, "learning_rate", 0.1),
        momentum=getattr(config, "momentum", 0.9),
        weight_decay=getattr(config, "weight_decay", 5e-4),
        nesterov=getattr(config, "nesterov", True),
    )

    epochs = getattr(config, "epochs", 50)
    eval_every = getattr(config, "eval_every", 1)
    verbose = getattr(config, "verbose", True)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    warmup_epochs = getattr(config, "warmup_epochs", 5)
    warmup_steps = steps_per_epoch * warmup_epochs
    lr_schedule = getattr(config, "lr_schedule", "cosine")

    if lr_schedule == "cosine":
        def lr_lambda(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
        "epoch_times": [],
        "learning_rates": [],
    }

    current_step = 0
    epoch_start_time = time.time()
    model_dtype = next(model.parameters()).dtype

    if verbose:
        print("=" * 70)
        print("Starting Training")
        print("=" * 70)
        print(f"Total epochs: {epochs}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print("-" * 70)

    for epoch in range(epochs):
        epoch_losses = []
        epoch_correct = 0
        epoch_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            if isinstance(labels, (list, tuple)):
                labels = labels[0]
            labels = labels.squeeze().long()
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)

            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            outputs = model(images.to(model_dtype))
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                train_loss = loss.item()
                train_acc = (outputs.argmax(1) == labels).float().mean().item()
                epoch_losses.append(train_loss)
                epoch_correct += (outputs.argmax(1) == labels).sum().item()
                epoch_total += labels.size(0)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["learning_rates"].append(scheduler.get_last_lr()[0])
            current_step += 1

        epoch_time = time.time() - epoch_start_time
        history["epoch_times"].append(epoch_time)
        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0
        epoch_train_acc = epoch_correct / epoch_total if epoch_total > 0 else 0

        if epoch % eval_every == 0:
            eval_results, _ = evaluate(
                model, test_loader, config, num_classes, verbose=False
            )
            test_acc = eval_results["top1_accuracy"]
            history["test_acc"].append(test_acc)

            try:
                curves_dir = os.environ.get("EXPERIMENT_OUTPUT_DIR")
                if curves_dir:
                    curves_path = os.path.join(curves_dir, "training_curves.json")
                    with open(curves_path, "w") as f:
                        json.dump(history, f)
            except Exception:
                pass

            model.train()
        else:
            test_acc = None

        if verbose:
            test_acc_str = f"{test_acc:.4f}" if test_acc is not None else "N/A"
            lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"Train Acc: {epoch_train_acc:.4f} | "
                f"Test Acc: {test_acc_str} | "
                f"Time: {epoch_time:.2f}s | "
                f"LR: {lr:.6f}"
            )

        epoch_start_time = time.time()

    if verbose:
        print("-" * 70)
        print("Training completed!")
        print("=" * 70)

    return history


def evaluate(
    model,
    test_loader,
    config,
    num_classes: int,
    verbose: bool = True,
    save_errors: bool = False,
    output_dir: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], float]:
    """
    Evaluate model on test set with accuracy and AUC.

    Returns:
        tuple: (eval_results dict, eval_time_seconds)
    """
    model.eval()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    starter.record()

    all_probs = []
    all_labels = []
    all_preds = []

    model_dtype = next(model.parameters()).dtype

    with torch.no_grad():
        for images, labels in test_loader:
            if isinstance(labels, (list, tuple)):
                labels = labels[0]
            labels = labels.squeeze().long()
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)

            images = images.cuda(non_blocking=True)
            outputs = model(images.to(model_dtype))
            probs = F.softmax(outputs.float(), dim=1)
            preds = outputs.argmax(1)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
            all_preds.append(preds.cpu())

    probs = torch.cat(all_probs, dim=0)
    labels = torch.cat(all_labels, dim=0)
    preds = torch.cat(all_preds, dim=0)

    ender.record()
    torch.cuda.synchronize()
    eval_time = starter.elapsed_time(ender) * 1e-3

    # Accuracy
    top1_accuracy = (preds == labels).float().mean().item()
    top5_k = min(5, num_classes)
    _, top5_preds = probs.topk(top5_k, dim=1)
    top5_correct = (top5_preds == labels.unsqueeze(1)).any(dim=1)
    top5_accuracy = top5_correct.float().mean().item()

    # AUC (one-vs-rest for multi-class)
    try:
        y_true = labels.numpy()
        y_score = probs.numpy()
        if num_classes == 2:
            auc = roc_auc_score(y_true, y_score[:, 1])
        else:
            auc = roc_auc_score(
                y_true, y_score, multi_class="ovr", average="macro"
            )
    except Exception:
        auc = 0.0

    # Per-class accuracy
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    per_class_accuracy = {}
    per_class_correct = {}
    per_class_total = {}
    for class_idx in range(num_classes):
        class_name = class_names[class_idx] if class_idx < len(class_names) else str(class_idx)
        class_mask = labels == class_idx
        class_total = class_mask.sum().item()
        if class_total > 0:
            class_correct = ((preds == labels) & class_mask).sum().item()
            per_class_accuracy[class_name] = class_correct / class_total
            per_class_correct[class_name] = int(class_correct)
            per_class_total[class_name] = int(class_total)
        else:
            per_class_accuracy[class_name] = 0.0
            per_class_correct[class_name] = 0
            per_class_total[class_name] = 0

    # Confusion matrix
    confusion_matrix = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(labels.cpu().tolist(), preds.cpu().tolist()):
        confusion_matrix[t][p] += 1

    misclassified_mask = preds != labels
    misclassified_indices = torch.where(misclassified_mask)[0]
    misclassified_samples = []

    if len(misclassified_indices) > 0 and save_errors:
        wrong_confidences = probs[misclassified_indices, preds[misclassified_indices]]
        sorted_order = torch.argsort(wrong_confidences, descending=True)
        max_errors = 100
        for rank, sort_idx in enumerate(sorted_order[:max_errors]):
            idx = misclassified_indices[sort_idx].item()
            pred_class = preds[idx].item()
            true_class = labels[idx].item()
            confidence = probs[idx, pred_class].item()
            true_confidence = probs[idx, true_class].item()
            top3_probs, top3_classes = probs[idx].topk(min(3, num_classes))
            top3_predictions = [
                {"class": class_names[c.item()] if c.item() < len(class_names) else str(c.item()), "confidence": p.item()}
                for c, p in zip(top3_classes, top3_probs)
            ]
            misclassified_samples.append({
                "index": idx,
                "rank": rank,
                "predicted_class": class_names[pred_class] if pred_class < len(class_names) else str(pred_class),
                "predicted_class_idx": pred_class,
                "true_class": class_names[true_class] if true_class < len(class_names) else str(true_class),
                "true_class_idx": true_class,
                "confidence": confidence,
                "true_class_confidence": true_confidence,
                "top3_predictions": top3_predictions,
            })

    eval_results = {
        "top1_accuracy": top1_accuracy,
        "top5_accuracy": top5_accuracy,
        "auc": auc,
        "per_class_accuracy": per_class_accuracy,
        "per_class_correct": per_class_correct,
        "per_class_total": per_class_total,
        "confusion_matrix": confusion_matrix,
        "total_samples": len(labels),
        "total_correct_top1": int((preds == labels).sum().item()),
        "total_correct_top5": int(top5_correct.sum().item()),
        "total_misclassified": len(misclassified_indices),
    }
    if save_errors:
        eval_results["misclassified_samples"] = misclassified_samples
        if output_dir and len(misclassified_samples) > 0:
            _save_misclassified_images(
                misclassified_samples,
                test_loader.dataset,
                output_dir,
                max_samples=getattr(config, "num_error_samples", 10),
                class_names=class_names,
            )

    if verbose:
        print("=" * 70)
        print("Evaluation Results")
        print("=" * 70)
        print(f"Top-1 Accuracy:    {top1_accuracy:.4f} ({top1_accuracy*100:.2f}%)")
        print(f"Top-5 Accuracy:    {top5_accuracy:.4f} ({top5_accuracy*100:.2f}%)")
        print(f"AUC:               {auc:.4f}")
        print(f"Evaluation Time:   {eval_time:.2f} seconds")
        print("=" * 70)

    model.train()
    return eval_results, eval_time


def _save_misclassified_images(
    misclassified_samples: List[Dict],
    test_dataset,
    output_dir: str,
    max_samples: int = 10,
    class_names: Optional[List[str]] = None,
) -> None:
    """Save misclassified images for VLM analysis. Denormalizes for display."""
    try:
        from PIL import Image
    except ImportError:
        return

    from medmnist_loader import MEDMNIST_MEAN, MEDMNIST_STD

    errors_dir = Path(output_dir) / "misclassified_images"
    errors_dir.mkdir(parents=True, exist_ok=True)

    # Denormalization (MedMNIST: mean=[.5], std=[.5])
    mean = np.array(MEDMNIST_MEAN).reshape(1, 3, 1, 1)
    std = np.array(MEDMNIST_STD).reshape(1, 3, 1, 1)

    saved = []
    for i, sample in enumerate(misclassified_samples[:max_samples]):
        idx = sample["index"]
        try:
            img_tensor, _ = test_dataset[idx]
            if isinstance(img_tensor, torch.Tensor):
                img = img_tensor.unsqueeze(0)  # (1, C, H, W)
                img_np = img.numpy()
                img_np = img_np * std + mean
                img_array = (img_np.squeeze(0).transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            else:
                img_array = np.array(img_tensor)
                if img_array.ndim == 2:
                    img_array = np.stack([img_array] * 3, axis=-1)

            filename = f"error_{i:03d}_true_{sample['true_class']}_pred_{sample['predicted_class']}.png"
            img_path = errors_dir / filename
            Image.fromarray(img_array).save(img_path)
            sample["image_path"] = str(img_path)
            saved.append(sample)
        except Exception:
            continue

    metadata_path = errors_dir / "misclassified_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(saved, f, indent=2)
