"""
Training and evaluation utilities for CIFAR-10 classification.

This module provides a unified train() and evaluate() function that work with
any model architecture and the Config class for hyperparameters.

Usage:
    from config import Config
    from train_utils import train, evaluate
    from cifar_loader import get_cifar_loaders
    
    # Create data loaders
    train_loader, test_loader = get_cifar_loaders(
        data_dir=Config.data_dir,
        batch_size=Config.batch_size,
        flip=Config.flip,
        translate=Config.translate,
        cutout=Config.cutout
    )
    
    # Train model
    model = YourModel()
    history = train(model, train_loader, test_loader, Config)
    
    # Final evaluation
    eval_results, eval_time = evaluate(model, test_loader, Config)
    accuracy = eval_results["top1_accuracy"]
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def train(model, train_loader, test_loader, config):
    """
    Train a model on CIFAR-10 using the provided configuration.
    
    Args:
        model: PyTorch model to train (should be on GPU)
        train_loader: CifarLoader instance for training data
        test_loader: CifarLoader instance for test data
        config: Config object or Config class with hyperparameters
        
    Returns:
        dict: Training history with losses, accuracies, and times
    """
    model.train()
    
    # Setup loss function
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    
    # Setup optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        nesterov=config.nesterov
    )
    
    # Setup learning rate scheduler
    steps_per_epoch = len(train_loader) // train_loader.batch_size
    total_steps = steps_per_epoch * config.epochs
    
    if config.lr_schedule == 'cosine':
        warmup_steps = steps_per_epoch * config.warmup_epochs
        
        def lr_lambda(step):
            if step < warmup_steps:
                # Linear warmup
                return (step + 1) / warmup_steps
            else:
                # Cosine decay
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    elif config.lr_schedule == 'step':
        milestones = [s * steps_per_epoch for s in config.lr_decay_steps]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=config.lr_decay_factor
        )
    
    else:  # constant
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': [],
        'epoch_times': [],
        'learning_rates': []
    }
    
    current_step = 0
    epoch_start_time = time.time()
    model_dtype = next(model.parameters()).dtype

    if config.verbose:
        print("="*70)
        print("Starting Training")
        print("="*70)
        print(f"Total epochs: {config.epochs}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Total steps: {total_steps}")
        print("-"*70)
    
    for batch_idx, (indices, images, labels) in enumerate(train_loader):
        # Check if we've completed an epoch
        if current_step > 0 and current_step % steps_per_epoch == 0:
            epoch = current_step // steps_per_epoch
            epoch_time = time.time() - epoch_start_time
            history['epoch_times'].append(epoch_time)
            
            # Evaluate on test set
            if epoch % config.eval_every == 0:
                eval_results, _ = evaluate(model, test_loader, config, verbose=False)
                # Extract top-1 accuracy from results (evaluate now returns a dict)
                test_acc = eval_results["top1_accuracy"] if isinstance(eval_results, dict) else eval_results
                history['test_acc'].append(test_acc)

                # Incrementally save training curves so partial results
                # survive if the process is killed (e.g. timeout)
                try:
                    curves_dir = os.environ.get('EXPERIMENT_OUTPUT_DIR')
                    if curves_dir:
                        curves_path = os.path.join(curves_dir, 'training_curves.json')
                        with open(curves_path, 'w') as _cf:
                            json.dump(history, _cf)
                except Exception:
                    pass

                model.train()
            else:
                test_acc = None
            
            if config.verbose:
                test_acc_str = f"{test_acc:.4f}" if test_acc is not None else "N/A"
                lr = scheduler.get_last_lr()[0]
                print(f"Epoch {epoch:3d}/{config.epochs} | "
                      f"Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Test Acc: {test_acc_str} | "
                      f"Time: {epoch_time:.2f}s | "
                      f"LR: {lr:.6f}")
            
            epoch_start_time = time.time()
            
            # Stop if we've completed all epochs
            if epoch >= config.epochs:
                break
        
        # Forward pass (cast images to match model dtype for half-precision support)
        outputs = model(images.to(model_dtype))
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        with torch.no_grad():
            train_loss = loss.item()
            train_acc = (outputs.argmax(1) == labels).float().mean().item()
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['learning_rates'].append(scheduler.get_last_lr()[0])
        
        current_step += 1
        
        if current_step >= total_steps:
            break
    
    if config.verbose:
        print("-"*70)
        print("Training completed!")
        print("="*70)
    
    return history


def evaluate(model, test_loader, config, verbose=True, save_errors=False, output_dir=None):
    """
    Evaluate model accuracy on test set with detailed metrics.
    
    Args:
        model: PyTorch model to evaluate
        test_loader: CifarLoader instance for test data
        config: Config object or Config class with hyperparameters
        verbose: Print evaluation results
        save_errors: Whether to save misclassified samples for analysis
        output_dir: Directory to save error samples and detailed metrics
        
    Returns:
        tuple: (eval_results dict, eval_time_seconds)
        
        eval_results contains:
            - top1_accuracy: float
            - top5_accuracy: float
            - per_class_accuracy: dict mapping class name to accuracy
            - confusion_matrix: 10x10 list of lists
            - misclassified_samples: list of dicts (if save_errors=True)
    """
    model.eval()
    
    # Time the evaluation using CUDA events for accurate GPU timing
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    
    starter.record()
    
    with torch.no_grad():
        # Get all test images and labels (cast to model dtype for half-precision support)
        test_images = test_loader.normalize(test_loader.images)
        model_dtype = next(model.parameters()).dtype
        test_images = test_images.to(model_dtype)
        test_labels = test_loader.labels
        raw_images = test_loader.images  # Unnormalized for saving
        
        tta_level = config.tta_level if hasattr(config, 'tta_level') else 0
        
        if tta_level == 0:
            # Basic inference - no augmentation
            logits_list = []
            for batch_images in test_images.split(1000):
                logits = model(batch_images)
                logits_list.append(logits)
            logits = torch.cat(logits_list)
            
        elif tta_level == 1:
            # Mirror augmentation (horizontal flip)
            logits_list = []
            for batch_images in test_images.split(1000):
                logits_normal = model(batch_images)
                logits_flipped = model(batch_images.flip(-1))
                logits = 0.5 * (logits_normal + logits_flipped)
                logits_list.append(logits)
            logits = torch.cat(logits_list)
            
        elif tta_level == 2:
            # Mirror + translation augmentation
            logits_list = []
            pad = 1
            test_images_padded = F.pad(test_images, (pad,)*4, 'reflect')
            
            for batch_images, batch_padded in zip(test_images.split(1000), 
                                                   test_images_padded.split(1000)):
                # Original and flipped
                logits_normal = model(batch_images)
                logits_flipped = model(batch_images.flip(-1))
                logits_base = 0.5 * (logits_normal + logits_flipped)
                
                # Translated versions
                translate_1 = batch_padded[:, :, 0:32, 0:32]
                translate_2 = batch_padded[:, :, 2:34, 2:34]
                
                logits_t1 = 0.5 * (model(translate_1) + model(translate_1.flip(-1)))
                logits_t2 = 0.5 * (model(translate_2) + model(translate_2.flip(-1)))
                logits_translate = 0.5 * (logits_t1 + logits_t2)
                
                logits = 0.5 * (logits_base + logits_translate)
                logits_list.append(logits)
            logits = torch.cat(logits_list)
        
        else:
            raise ValueError(f"Invalid tta_level: {tta_level}. Must be 0, 1, or 2.")
        
        # Compute probabilities and predictions
        probs = F.softmax(logits.float(), dim=1)
        predictions = logits.argmax(1)
        
        # Top-1 accuracy
        top1_accuracy = (predictions == test_labels).float().mean().item()
        
        # Top-5 accuracy
        _, top5_preds = logits.topk(5, dim=1)
        top5_correct = (top5_preds == test_labels.unsqueeze(1)).any(dim=1)
        top5_accuracy = top5_correct.float().mean().item()
        
        # Per-class accuracy
        per_class_accuracy = {}
        per_class_correct = {}
        per_class_total = {}
        
        for class_idx, class_name in enumerate(CIFAR10_CLASSES):
            class_mask = test_labels == class_idx
            class_total = class_mask.sum().item()
            if class_total > 0:
                class_correct = ((predictions == test_labels) & class_mask).sum().item()
                per_class_accuracy[class_name] = class_correct / class_total
                per_class_correct[class_name] = int(class_correct)
                per_class_total[class_name] = int(class_total)
            else:
                per_class_accuracy[class_name] = 0.0
                per_class_correct[class_name] = 0
                per_class_total[class_name] = 0
        
        # Confusion matrix (10x10)
        confusion_matrix = [[0] * 10 for _ in range(10)]
        for true_label, pred_label in zip(test_labels.cpu().tolist(), predictions.cpu().tolist()):
            confusion_matrix[true_label][pred_label] += 1
        
        # Find misclassified samples (sorted by confidence in wrong prediction)
        misclassified_mask = predictions != test_labels
        misclassified_indices = torch.where(misclassified_mask)[0]
        
        misclassified_samples = []
        if len(misclassified_indices) > 0:
            # Get confidence of the wrong prediction
            wrong_confidences = probs[misclassified_indices, predictions[misclassified_indices]]
            # Sort by confidence (highest confidence errors are most interesting)
            sorted_order = torch.argsort(wrong_confidences, descending=True)
            
            # Get top errors (limit to avoid memory issues)
            max_errors_to_track = 100
            for rank, sort_idx in enumerate(sorted_order[:max_errors_to_track]):
                idx = misclassified_indices[sort_idx].item()
                pred_class = predictions[idx].item()
                true_class = test_labels[idx].item()
                confidence = probs[idx, pred_class].item()
                true_confidence = probs[idx, true_class].item()
                
                # Get top-3 predictions for this sample
                top3_probs, top3_classes = probs[idx].topk(3)
                top3_predictions = [
                    {"class": CIFAR10_CLASSES[c.item()], "confidence": p.item()}
                    for c, p in zip(top3_classes, top3_probs)
                ]
                
                misclassified_samples.append({
                    "index": idx,
                    "rank": rank,
                    "predicted_class": CIFAR10_CLASSES[pred_class],
                    "predicted_class_idx": pred_class,
                    "true_class": CIFAR10_CLASSES[true_class],
                    "true_class_idx": true_class,
                    "confidence": confidence,
                    "true_class_confidence": true_confidence,
                    "top3_predictions": top3_predictions,
                })
    
    ender.record()
    torch.cuda.synchronize()
    eval_time = starter.elapsed_time(ender) * 1e-3  # Convert to seconds
    
    # Save misclassified images if requested
    if save_errors and output_dir and len(misclassified_samples) > 0:
        _save_misclassified_images(
            misclassified_samples,
            raw_images,
            output_dir,
            max_samples=getattr(config, 'num_error_samples', 10)
        )
    
    # Build result dictionary
    eval_results = {
        "top1_accuracy": top1_accuracy,
        "top5_accuracy": top5_accuracy,
        "per_class_accuracy": per_class_accuracy,
        "per_class_correct": per_class_correct,
        "per_class_total": per_class_total,
        "confusion_matrix": confusion_matrix,
        "total_samples": len(test_labels),
        "total_correct_top1": int((predictions == test_labels).sum().item()),
        "total_correct_top5": int(top5_correct.sum().item()),
        "total_misclassified": len(misclassified_indices),
        "tta_level": tta_level,
    }
    
    if save_errors:
        eval_results["misclassified_samples"] = misclassified_samples
    
    if verbose:
        tta_str = ["No TTA", "Mirror TTA", "Mirror+Translate TTA"][tta_level]
        print("="*70)
        print("Evaluation Results")
        print("="*70)
        print(f"Top-1 Accuracy:    {top1_accuracy:.4f} ({top1_accuracy*100:.2f}%)")
        print(f"Top-5 Accuracy:    {top5_accuracy:.4f} ({top5_accuracy*100:.2f}%)")
        print(f"Evaluation Time:   {eval_time:.2f} seconds")
        print(f"TTA Level:         {tta_level} ({tta_str})")
        print("-"*70)
        print("Per-Class Accuracy:")
        for class_name in CIFAR10_CLASSES:
            acc = per_class_accuracy[class_name]
            correct = per_class_correct[class_name]
            total = per_class_total[class_name]
            print(f"  {class_name:12s}: {acc:.4f} ({correct}/{total})")
        print("="*70)
    
    model.train()
    return eval_results, eval_time


def _save_misclassified_images(
    misclassified_samples: List[Dict],
    raw_images: torch.Tensor,
    output_dir: str,
    max_samples: int = 10
) -> None:
    """Save misclassified images to disk for VLM analysis.
    
    Args:
        misclassified_samples: List of misclassified sample info
        raw_images: Unnormalized test images tensor (N, C, H, W)
        output_dir: Directory to save images
        max_samples: Maximum number of images to save
    """
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        print("Warning: PIL not available, skipping image saving")
        return
    
    errors_dir = Path(output_dir) / "misclassified_images"
    errors_dir.mkdir(parents=True, exist_ok=True)
    
    saved_samples = []
    for i, sample in enumerate(misclassified_samples[:max_samples]):
        idx = sample["index"]
        
        # Get image and convert to numpy (C, H, W) -> (H, W, C)
        img_tensor = raw_images[idx].cpu()
        
        # Handle different tensor formats
        if img_tensor.dtype == torch.float16:
            img_tensor = img_tensor.float()
        
        # Denormalize if needed (assuming values are in [0, 1] or [0, 255])
        if img_tensor.max() <= 1.0:
            img_array = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        else:
            img_array = img_tensor.permute(1, 2, 0).numpy().astype(np.uint8)
        
        # Save image
        filename = f"error_{i:03d}_true_{sample['true_class']}_pred_{sample['predicted_class']}.png"
        img_path = errors_dir / filename
        
        img = Image.fromarray(img_array)
        img.save(img_path)
        
        # Update sample with image path
        sample["image_path"] = str(img_path)
        saved_samples.append(sample)
    
    # Save metadata JSON
    metadata_path = errors_dir / "misclassified_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(saved_samples, f, indent=2)
    
    print(f"Saved {len(saved_samples)} misclassified images to {errors_dir}")


# =============================================================================
# Heatmap Generation (GradCAM, Attention Rollout, Input Gradient Saliency)
# =============================================================================

def _find_last_conv_layer(model: nn.Module) -> Optional[nn.Module]:
    """Find the last Conv2d layer in the model."""
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _find_attention_layers(model: nn.Module) -> List[nn.Module]:
    """Find self-attention layers in the model.

    Looks for nn.MultiheadAttention instances or modules with 'attn'/'attention'
    in their name that could produce attention weights.
    """
    attention_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            attention_layers.append(module)
        elif ('attn' in name.lower() or 'attention' in name.lower()):
            # Check if it has a forward method and looks like an attention module
            if hasattr(module, 'forward') and isinstance(module, nn.Module):
                # Avoid adding parent containers that contain the actual attention
                if not any(isinstance(child, nn.MultiheadAttention) for child in module.children()):
                    # Only add leaf-like attention modules with parameters
                    if sum(1 for _ in module.parameters()) > 0:
                        attention_layers.append(module)
    return attention_layers


def _detect_heatmap_method(model: nn.Module) -> Tuple[str, Any]:
    """Detect which heatmap method to use based on model architecture.

    Uses a heuristic: if attention layers outnumber conv layers, the model is
    transformer-dominant and Attention Rollout is preferred. Otherwise GradCAM
    is used for CNNs. Falls back to Input Gradient Saliency for models without
    conv or attention layers (e.g., MLP-Mixers, Linear Mixers).

    Returns:
        Tuple of (method_name, method_data):
        - ("gradcam", last_conv_layer)
        - ("attention_rollout", attention_layers_list)
        - ("saliency", None) — universal fallback
    """
    last_conv = _find_last_conv_layer(model)
    attn_layers = _find_attention_layers(model)
    num_conv = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))

    # Prefer attention rollout for transformer-dominant models
    # (e.g., ViTs with a single Conv2d patch embedding but many attention layers)
    if attn_layers and len(attn_layers) >= num_conv:
        return ("attention_rollout", attn_layers)

    if last_conv is not None:
        return ("gradcam", last_conv)

    return ("saliency", None)


def _compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    target_layer: nn.Module,
) -> Optional[torch.Tensor]:
    """Compute GradCAM heatmap for a single image and target class.

    Args:
        model: The model (in eval mode, on GPU)
        input_tensor: Single image tensor (1, C, H, W)
        target_class: Class index to compute GradCAM for
        target_layer: The conv layer to hook into

    Returns:
        Heatmap tensor (H, W) normalized to [0, 1], or None on failure
    """
    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        with torch.enable_grad():
            input_tensor = input_tensor.clone().requires_grad_(False)
            output = model(input_tensor)

            model.zero_grad()
            target_score = output[0, target_class]
            target_score.backward()

        if not activations or not gradients:
            return None

        act = activations[0]  # (1, C, H, W)
        grad = gradients[0]   # (1, C, H, W)

        # Global average pool gradients to get weights
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted sum of activations
        cam = (weights * act).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Upsample to input size (32x32 for CIFAR-10)
        cam = F.interpolate(cam, size=(32, 32), mode='bilinear', align_corners=False)
        cam = cam[0, 0]  # (32, 32)

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu()
    finally:
        fh.remove()
        bh.remove()


def _compute_attention_rollout(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attention_layers: List[nn.Module],
) -> Optional[torch.Tensor]:
    """Compute Attention Rollout heatmap for a single image.

    Aggregates self-attention across layers to show which spatial regions
    the model attends to. Class-agnostic (1 heatmap per image).

    Args:
        model: The model (in eval mode, on GPU)
        input_tensor: Single image tensor (1, C, H, W)
        attention_layers: List of attention modules to hook

    Returns:
        Heatmap tensor (H, W) normalized to [0, 1], or None on failure
    """
    captured_attentions = []
    hooks = []

    def make_hook(layer_idx):
        def hook_fn(module, inp, out):
            # nn.MultiheadAttention returns (attn_output, attn_weights)
            if isinstance(out, tuple) and len(out) >= 2:
                attn_weights = out[1]  # (batch, seq_len, seq_len)
                if attn_weights is not None:
                    captured_attentions.append(attn_weights.detach())
        return hook_fn

    try:
        for i, layer in enumerate(attention_layers):
            h = layer.register_forward_hook(make_hook(i))
            hooks.append(h)

        with torch.no_grad():
            model(input_tensor)

        if not captured_attentions:
            return None

        # Process attention matrices
        rollout = None
        for attn in captured_attentions:
            # attn shape: (batch, seq_len, seq_len) or (batch, heads, seq_len, seq_len)
            if attn.dim() == 4:
                # Average across heads
                attn = attn.mean(dim=1)  # (batch, seq_len, seq_len)

            attn = attn[0]  # (seq_len, seq_len)
            seq_len = attn.shape[0]

            # Add identity (residual connections)
            identity = torch.eye(seq_len, device=attn.device)
            attn = 0.5 * attn + 0.5 * identity

            # Normalize rows
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)

            if rollout is None:
                rollout = attn
            else:
                rollout = rollout @ attn

        if rollout is None:
            return None

        # Extract CLS token attention (row 0), excluding CLS token itself
        cls_attn = rollout[0, 1:]  # (num_patches,)
        num_patches = cls_attn.shape[0]

        # Reshape to spatial grid
        grid_size = int(num_patches ** 0.5)
        if grid_size * grid_size != num_patches:
            # Non-square patch count — truncate to nearest square
            cls_attn = cls_attn[:grid_size * grid_size]

        heatmap = cls_attn.reshape(grid_size, grid_size)

        # Upsample to 32x32
        heatmap = heatmap.unsqueeze(0).unsqueeze(0).float()
        heatmap = F.interpolate(heatmap, size=(32, 32), mode='bilinear', align_corners=False)
        heatmap = heatmap.squeeze()

        # Normalize to [0, 1]
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max - h_min > 1e-8:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = torch.zeros_like(heatmap)

        return heatmap.cpu()
    finally:
        for h in hooks:
            h.remove()


def _compute_saliency(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> Optional[torch.Tensor]:
    """Compute Input Gradient Saliency for a single image and target class.

    Universal fallback that works for any differentiable model.

    Args:
        model: The model (in eval mode, on GPU)
        input_tensor: Single image tensor (1, C, H, W)
        target_class: Class index to compute saliency for

    Returns:
        Heatmap tensor (H, W) normalized to [0, 1], or None on failure
    """
    input_copy = input_tensor.clone().detach().requires_grad_(True)

    with torch.enable_grad():
        output = model(input_copy)

        model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()

    if input_copy.grad is None:
        return None

    # Max across RGB channels
    saliency = input_copy.grad.abs().max(dim=1)[0]  # (1, H, W)
    saliency = saliency[0]  # (H, W)

    # Light Gaussian blur for smoothing
    saliency = saliency.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    kernel_size = 3
    padding = kernel_size // 2
    # Create Gaussian kernel
    sigma = 1.0
    x = torch.arange(kernel_size, dtype=saliency.dtype, device=saliency.device) - padding
    gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    kernel_1d = gauss / gauss.sum()
    kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, k, k)
    saliency = F.conv2d(saliency, kernel_2d, padding=padding)
    saliency = saliency[0, 0]  # (H, W)

    # Normalize to [0, 1]
    s_min, s_max = saliency.min(), saliency.max()
    if s_max - s_min > 1e-8:
        saliency = (saliency - s_min) / (s_max - s_min)
    else:
        saliency = torch.zeros_like(saliency)

    return saliency.cpu()


def _overlay_heatmap(image_array, heatmap, alpha: float = 0.5):
    """Overlay a heatmap on an image using jet colormap.

    Args:
        image_array: numpy array (H, W, 3) uint8
        heatmap: numpy array (H, W) float in [0, 1]
        alpha: Blending factor

    Returns:
        Blended image as numpy array (H, W, 3) uint8
    """
    import numpy as np

    try:
        from matplotlib.cm import jet
        heatmap_colored = jet(heatmap)[:, :, :3]  # (H, W, 3) float in [0, 1]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    except ImportError:
        # Fallback: simple red-channel overlay
        heatmap_colored = np.zeros((*heatmap.shape, 3), dtype=np.uint8)
        heatmap_colored[:, :, 0] = (heatmap * 255).astype(np.uint8)

    blended = (alpha * heatmap_colored.astype(np.float32) +
               (1 - alpha) * image_array.astype(np.float32))
    return blended.clip(0, 255).astype(np.uint8)


def generate_heatmap_visualizations(
    model: nn.Module,
    test_images: torch.Tensor,
    raw_images: torch.Tensor,
    test_labels: torch.Tensor,
    misclassified_samples: List[Dict],
    output_dir: str,
    max_samples: int = 10,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generate heatmap visualizations for misclassified samples.

    Auto-detects architecture type and uses:
    - GradCAM for CNN-based models (2 heatmaps per sample: predicted + true class)
    - Attention Rollout for transformer models (1 heatmap per sample, class-agnostic)
    - Input Gradient Saliency as universal fallback (2 heatmaps per sample)

    Args:
        model: Trained model (on GPU, in eval mode)
        test_images: Normalized test images tensor (N, C, H, W)
        raw_images: Unnormalized test images tensor (N, C, H, W)
        test_labels: Test labels tensor (N,)
        misclassified_samples: List of misclassified sample dicts from evaluate()
        output_dir: Directory to save heatmap images
        max_samples: Maximum number of samples to generate heatmaps for

    Returns:
        Metadata dict with method info and per-sample heatmap paths
    """
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        print("Warning: PIL not available, skipping heatmap generation")
        return {}

    heatmap_dir = Path(output_dir) / "misclassified_images"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    # Detect method
    method, method_data = _detect_heatmap_method(model)
    print(f"Heatmap method: {method}")

    # Save and restore model state
    was_training = model.training
    original_dtype = next(model.parameters()).dtype
    if original_dtype == torch.float16:
        model = model.float()
        test_images = test_images.float()

    model.eval()

    metadata = {
        "method": method,
        "samples": [],
    }

    # Add method-specific metadata
    if method == "gradcam":
        # Find target layer name for metadata
        for name, module in model.named_modules():
            if module is method_data:
                metadata["target_layer"] = name
                break
    elif method == "attention_rollout":
        metadata["num_attention_layers"] = len(method_data)

    class_names = class_names or CIFAR10_CLASSES

    for i, sample in enumerate(misclassified_samples[:max_samples]):
        try:
            idx = sample["index"]
            pred_class_idx = sample.get("predicted_class_idx", sample.get("predicted_class", 0))
            true_class_idx = sample.get("true_class_idx", sample.get("true_class", 0))

            # Handle class names vs indices
            if isinstance(pred_class_idx, str):
                pred_class_idx = class_names.index(pred_class_idx) if pred_class_idx in class_names else 0
            if isinstance(true_class_idx, str):
                true_class_idx = class_names.index(true_class_idx) if true_class_idx in class_names else 0

            pred_class_name = class_names[pred_class_idx] if pred_class_idx < len(class_names) else str(pred_class_idx)
            true_class_name = class_names[true_class_idx] if true_class_idx < len(class_names) else str(true_class_idx)

            input_tensor = test_images[idx:idx+1]  # (1, C, H, W)

            # Get raw image for overlay
            raw_img = raw_images[idx].cpu()
            if raw_img.dtype == torch.float16:
                raw_img = raw_img.float()
            if raw_img.max() <= 1.0:
                img_array = (raw_img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            else:
                img_array = raw_img.permute(1, 2, 0).numpy().astype(np.uint8)

            sample_meta = {"index": idx}

            if method == "gradcam":
                # GradCAM: 2 heatmaps per sample (predicted + true class)
                hm_pred = _compute_gradcam(model, input_tensor, pred_class_idx, method_data)
                if hm_pred is not None:
                    overlay_pred = _overlay_heatmap(img_array, hm_pred.numpy())
                    pred_path = heatmap_dir / f"heatmap_{i:03d}_predicted_{pred_class_name}.png"
                    Image.fromarray(overlay_pred).save(pred_path)
                    sample_meta["heatmap_predicted_path"] = str(pred_path)

                hm_true = _compute_gradcam(model, input_tensor, true_class_idx, method_data)
                if hm_true is not None:
                    overlay_true = _overlay_heatmap(img_array, hm_true.numpy())
                    true_path = heatmap_dir / f"heatmap_{i:03d}_true_{true_class_name}.png"
                    Image.fromarray(overlay_true).save(true_path)
                    sample_meta["heatmap_true_path"] = str(true_path)

            elif method == "attention_rollout":
                # Attention Rollout: 1 heatmap per sample (class-agnostic)
                hm = _compute_attention_rollout(model, input_tensor, method_data)
                if hm is not None:
                    overlay = _overlay_heatmap(img_array, hm.numpy())
                    attn_path = heatmap_dir / f"heatmap_{i:03d}_attention.png"
                    Image.fromarray(overlay).save(attn_path)
                    sample_meta["heatmap_path"] = str(attn_path)
                elif i == 0:
                    # Attention rollout failed on first sample (likely need_weights=False
                    # or custom attention format) — fall back to saliency for all samples
                    print("Attention rollout returned None, falling back to saliency")
                    method = "saliency"
                    metadata["method"] = "saliency"
                    # Generate saliency for this first sample
                    hm_pred = _compute_saliency(model, input_tensor, pred_class_idx)
                    if hm_pred is not None:
                        overlay_pred = _overlay_heatmap(img_array, hm_pred.numpy())
                        pred_path = heatmap_dir / f"heatmap_{i:03d}_predicted_{pred_class_name}.png"
                        Image.fromarray(overlay_pred).save(pred_path)
                        sample_meta["heatmap_predicted_path"] = str(pred_path)
                    hm_true = _compute_saliency(model, input_tensor, true_class_idx)
                    if hm_true is not None:
                        overlay_true = _overlay_heatmap(img_array, hm_true.numpy())
                        true_path = heatmap_dir / f"heatmap_{i:03d}_true_{true_class_name}.png"
                        Image.fromarray(overlay_true).save(true_path)
                        sample_meta["heatmap_true_path"] = str(true_path)

            elif method == "saliency":
                # Saliency: 2 heatmaps per sample (predicted + true class)
                hm_pred = _compute_saliency(model, input_tensor, pred_class_idx)
                if hm_pred is not None:
                    overlay_pred = _overlay_heatmap(img_array, hm_pred.numpy())
                    pred_path = heatmap_dir / f"heatmap_{i:03d}_predicted_{pred_class_name}.png"
                    Image.fromarray(overlay_pred).save(pred_path)
                    sample_meta["heatmap_predicted_path"] = str(pred_path)

                hm_true = _compute_saliency(model, input_tensor, true_class_idx)
                if hm_true is not None:
                    overlay_true = _overlay_heatmap(img_array, hm_true.numpy())
                    true_path = heatmap_dir / f"heatmap_{i:03d}_true_{true_class_name}.png"
                    Image.fromarray(overlay_true).save(true_path)
                    sample_meta["heatmap_true_path"] = str(true_path)

            metadata["samples"].append(sample_meta)

        except Exception as e:
            print(f"Warning: Heatmap generation failed for sample {i}: {e}")
            continue

    # Restore model state
    if original_dtype == torch.float16:
        model = model.half()
    if was_training:
        model.train()

    # Save metadata
    metadata_path = heatmap_dir / "heatmap_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated heatmaps for {len(metadata['samples'])} samples using {method}")
    return metadata


# Example usage
if __name__ == "__main__":
    """
    Example: Train and evaluate a simple CNN on CIFAR-10.
    """
    from cifar_loader import get_cifar_loaders
    from config import Config
    
    # Define a simple model
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
            self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(256 * 4 * 4, 128)
            self.fc2 = nn.Linear(128, 10)
            self.relu = nn.ReLU()
            
        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = self.pool(self.relu(self.conv3(x)))
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    # Display configuration
    Config.display()
    print()
    
    # Create data loaders
    print("Loading data...")
    train_loader, test_loader = get_cifar_loaders(
        data_dir=Config.data_dir,
        batch_size=Config.batch_size,
        flip=Config.flip,
        translate=Config.translate,
        cutout=Config.cutout,
        device='cuda'
    )
    
    print(f"Train examples: {len(train_loader)}")
    print(f"Test examples: {len(test_loader)}")
    print()
    
    # Create model
    print("Creating model...")
    model = SimpleCNN()
    
    if Config.use_half_precision:
        model = model.half()
    
    model = model.cuda()
    
    if Config.channels_last:
        model = model.to(memory_format=torch.channels_last)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print()
    
    # Train
    start_time = time.time()
    history = train(model, train_loader, test_loader, Config)
    train_time = time.time() - start_time
    
    print()
    print(f"Total training time: {train_time:.2f} seconds")
    print()
    
    # Final evaluation with TTA
    eval_results, eval_time = evaluate(model, test_loader, Config, verbose=True)
    accuracy = eval_results["top1_accuracy"]
    
    print()
    print("="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"Final Test Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Training Time:        {train_time:.2f} seconds")
    print(f"Evaluation Time:      {eval_time:.2f} seconds")
    print(f"Total Time:           {train_time + eval_time:.2f} seconds")
    print("="*70)
