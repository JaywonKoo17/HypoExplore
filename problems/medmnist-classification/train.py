"""
Main training script for MedMNIST classification (DermaMNIST, TissueMNIST, OrganSMNIST).

Compatible with the Research Agent experiment runner. Saves the same outputs as
CIFAR-10: metrics.json, training_curves.json, detailed_evaluation.json,
misclassified_images for error analysis. Reports both accuracy and AUC.

Usage:
    python train.py --config config.py --model model.py

Environment variables (set by experiment runner):
    EXPERIMENT_OUTPUT_DIR: Where to save results
    EXPERIMENT_DATASET: "dermamnist", "tissuemnist", or "organsmnist" (default: dermamnist)
    HP_CONFIG_PATH: Path to hyperparameter JSON (optional)
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from medmnist_loader import get_medmnist_loaders, get_dataset_info, MEDMNIST_IMAGE_SIZE
from train_utils import train, evaluate


def load_module_from_file(file_path, module_name):
    """Load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_model_class(module):
    """Find the model class in a module."""
    import torch.nn as nn
    import inspect

    if hasattr(module, "Model"):
        return module.Model

    model_classes = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if (
            issubclass(obj, nn.Module)
            and obj is not nn.Module
            and obj.__module__ == module.__name__
        ):
            model_classes.append((name, obj))

    if not model_classes:
        raise AttributeError("No model class found in module.")

    preferred_names = ["Model", "Net", "Network", "Classifier"]
    for pref in preferred_names:
        for name, cls in model_classes:
            if pref.lower() in name.lower():
                print(f"  Found model class: {name}")
                return cls

    name, cls = model_classes[-1]
    print(f"  Found model class: {name}")
    return cls


# Class names for MedMNIST subsets (from medmnist info)
CLASS_NAMES = {
    "dermamnist": [
        "actinic keratoses",
        "basal cell carcinoma",
        "benign keratosis",
        "dermatofibroma",
        "melanoma",
        "melanocytic nevi",
        "vascular lesions",
    ],
    "tissuemnist": [
        "Collecting Duct, Connecting Tubule",
        "Distal Convoluted Tubule",
        "Glomerular endothelial cells",
        "Interstitial endothelial cells",
        "Leukocytes",
        "Podocytes",
        "Proximal Tubule Segments",
        "Thick Ascending Limb",
    ],
    "organsmnist": [
        "bladder",
        "femur-left",
        "femur-right",
        "heart",
        "kidney-left",
        "kidney-right",
        "liver",
        "lung-left",
        "lung-right",
        "pancreas",
        "spleen",
    ],
    "retinamnist": ["0", "1", "2", "3", "4"],  # diabetic retinopathy severity
    "breastmnist": ["malignant", "normal/benign"],
}


def main():
    parser = argparse.ArgumentParser(description="Train MedMNIST model")
    parser.add_argument("--config", type=str, default="config.py", help="Path to config file")
    parser.add_argument("--model", type=str, default="model.py", help="Path to model file")
    args = parser.parse_args()

    dataset = os.environ.get("EXPERIMENT_DATASET", "dermamnist").lower()
    supported = ("dermamnist", "tissuemnist", "organsmnist", "retinamnist", "breastmnist")
    if dataset not in supported:
        print(f"Warning: Unknown dataset '{dataset}', using dermamnist")
        dataset = "dermamnist"

    image_size = int(os.environ.get("MEDMNIST_SIZE", str(MEDMNIST_IMAGE_SIZE)))

    info = get_dataset_info(dataset, size=image_size)
    num_classes = info["num_classes"]

    print("=" * 70)
    print("Loading Configuration")
    print("=" * 70)
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        sys.exit(1)

    config_module = load_module_from_file(config_path, "config_module")
    config = config_module.config

    # Override num_classes and input size for MedMNIST
    config["num_classes"] = num_classes
    config["in_channels"] = 3  # Always 3 after as_rgb
    config["input_size"] = info.get("image_size", image_size)

    print(f"Loaded: {config_path}")
    print(f"Dataset: {dataset} (num_classes={num_classes}, resolution={image_size}x{image_size})")
    print()

    print("Configuration:")
    print("-" * 70)
    for key, value in config.items():
        print(f"  {key:25s} = {value}")
    print("=" * 70)
    print()

    print("Loading Model")
    print("=" * 70)
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    model_module = load_module_from_file(model_path, "model_module")
    model_class = find_model_class(model_module)
    print(f"Loaded: {model_path}")
    print()

    print(f"Loading MedMNIST Dataset: {dataset}")
    print("=" * 70)
    train_loader, val_loader, test_loader = get_medmnist_loaders(
        dataset=dataset,
        batch_size=config.get("batch_size", 128),
        download=True,
        size=image_size,
    )
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print()

    print("Creating Model")
    print("=" * 70)
    model = model_class(config=config)

    if config.get("use_half_precision", True):
        model = model.half()

    model = model.cuda()
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_id)
        print(f"Using GPU: {device_id} ({device_name})")
    else:
        print("Warning: CUDA not available")

    if config.get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_class.__name__}")
    print(f"Parameters: {num_params:,}")

    flops = None
    model_summary_str = None
    try:
        from torchinfo import summary
        img_size = info.get("image_size", image_size)
        dummy_input_size = (1, 3, img_size, img_size)
        model_for_summary = model.float()
        summary_result = summary(
            model_for_summary,
            input_size=dummy_input_size,
            col_names=["input_size", "output_size", "num_params", "mult_adds"],
            verbose=0,
        )
        flops = summary_result.total_mult_adds
        model_summary_str = str(summary_result)
        if config.get("use_half_precision", True):
            model = model.half()
        print(f"FLOPs (MACs):     {flops:,}")
    except ImportError:
        print("Note: torchinfo not installed, skipping FLOPs")
    except Exception as e:
        print(f"Note: Could not compute FLOPs: {e}")

    print()

    class ConfigObj:
        pass

    config_obj = ConfigObj()
    for key, value in config.items():
        setattr(config_obj, key, value)
    config_obj.verbose = True
    config_obj.eval_every = 1
    config_obj.label_smoothing = config.get("label_smoothing", 0.1)
    config_obj.learning_rate = config.get("learning_rate", 0.1)
    config_obj.momentum = config.get("momentum", 0.9)
    config_obj.weight_decay = config.get("weight_decay", 5e-4)
    config_obj.nesterov = config.get("nesterov", True)
    config_obj.epochs = config.get("epochs", 50)
    config_obj.warmup_epochs = config.get("warmup_epochs", 5)
    config_obj.lr_schedule = config.get("lr_schedule", "cosine")

    output_dir = os.environ.get("EXPERIMENT_OUTPUT_DIR", str(Path(args.config).parent))

    print("Starting Training")
    print("=" * 70)
    train_start = time.time()
    history = train(
        model,
        train_loader,
        val_loader,
        test_loader,
        config_obj,
        num_classes=num_classes,
    )
    train_time = time.time() - train_start
    print()
    print(f"Total training time: {train_time:.2f} seconds")
    print()

    training_curves = {
        "train_loss": history.get("train_loss", []),
        "train_acc": history.get("train_acc", []),
        "test_acc": history.get("test_acc", []),
        "epoch_times": history.get("epoch_times", []),
        "learning_rates": history.get("learning_rates", []),
    }
    curves_path = Path(output_dir) / "training_curves.json"
    try:
        with open(curves_path, "w") as f:
            json.dump(training_curves, f, indent=2)
        print(f"Saved training curves to: {curves_path}")
    except Exception as e:
        print(f"Warning: Could not save training curves: {e}")

    print()
    print("Final Evaluation")
    print("=" * 70)
    class_names = CLASS_NAMES.get(dataset, [str(i) for i in range(num_classes)])
    eval_results, eval_time = evaluate(
        model,
        test_loader,
        config_obj,
        num_classes=num_classes,
        verbose=True,
        save_errors=True,
        output_dir=output_dir,
        class_names=class_names,
    )

    accuracy = eval_results["top1_accuracy"]
    auc = eval_results["auc"]

    # Generate attention heatmaps if requested (for ErrorAnalysisAgent)
    generate_heatmaps = os.environ.get("GENERATE_HEATMAPS") == "1"
    if generate_heatmaps and eval_results.get("misclassified_samples"):
        try:
            # Collect all test images for heatmap generation (DataLoader doesn't expose .images)
            all_images = []
            all_labels = []
            for batch_imgs, batch_lbls in test_loader:
                if isinstance(batch_lbls, (list, tuple)):
                    batch_lbls = batch_lbls[0]
                all_images.append(batch_imgs.cpu())
                all_labels.append(batch_lbls.squeeze().cpu())
            test_images = torch.cat(all_images, dim=0)
            test_labels = torch.cat(all_labels, dim=0)
            # Denormalize for raw display (MedMNIST: mean=[.5], std=[.5])
            from medmnist_loader import MEDMNIST_MEAN, MEDMNIST_STD
            mean = torch.tensor(MEDMNIST_MEAN).view(1, 3, 1, 1)
            std = torch.tensor(MEDMNIST_STD).view(1, 3, 1, 1)
            raw_images = (test_images * std + mean).clamp(0, 1)
            # Import heatmap generation from CIFAR-10 train_utils (shared logic)
            from importlib.util import spec_from_file_location, module_from_spec
            cifar_utils_path = Path(__file__).resolve().parent.parent / "cifar10-classification" / "train_utils.py"
            spec = spec_from_file_location("cifar_train_utils", cifar_utils_path)
            cifar_mod = module_from_spec(spec)
            spec.loader.exec_module(cifar_mod)
            generate_heatmap_visualizations = cifar_mod.generate_heatmap_visualizations
            num_hm = int(os.environ.get("NUM_HEATMAP_SAMPLES", "5"))
            heatmap_results = generate_heatmap_visualizations(
                model=model,
                test_images=test_images.cuda(),
                raw_images=raw_images,
                test_labels=test_labels,
                misclassified_samples=eval_results["misclassified_samples"],
                output_dir=output_dir,
                max_samples=num_hm,
                class_names=class_names,
            )
            print(f"Generated heatmaps for {len(heatmap_results.get('samples', []))} samples")
        except Exception as e:
            print(f"Warning: Heatmap generation failed: {e}")

    if model_summary_str:
        summary_path = Path(output_dir) / "model_summary.txt"
        try:
            with open(summary_path, "w") as f:
                f.write(model_summary_str)
        except Exception:
            pass

    detailed_results = {
        "experiment_name": config.get("experiment_name", "MedMNIST"),
        "dataset": dataset,
        "top1_accuracy": eval_results["top1_accuracy"],
        "top5_accuracy": eval_results["top5_accuracy"],
        "auc": eval_results["auc"],
        "per_class_accuracy": eval_results["per_class_accuracy"],
        "per_class_correct": eval_results.get("per_class_correct", {}),
        "per_class_total": eval_results.get("per_class_total", {}),
        "confusion_matrix": eval_results["confusion_matrix"],
        "total_samples": eval_results["total_samples"],
        "total_correct_top1": eval_results["total_correct_top1"],
        "total_correct_top5": eval_results["total_correct_top5"],
        "total_misclassified": eval_results["total_misclassified"],
        "tta_level": 0,  # MedMNIST does not use TTA; add for compatibility
        "training_time_seconds": train_time,
        "evaluation_time_seconds": eval_time,
        "total_time_seconds": train_time + eval_time,
        "model_parameters": num_params,
        "flops": flops,
    }
    eval_path = Path(output_dir) / "detailed_evaluation.json"
    try:
        with open(eval_path, "w") as f:
            json.dump(detailed_results, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not save detailed evaluation: {e}")

    metrics = {
        "accuracy": accuracy,
        "top1_accuracy": accuracy,
        "top5_accuracy": eval_results["top5_accuracy"],
        "auc": auc,
        "training_time_seconds": train_time,
        "evaluation_time_seconds": eval_time,
        "total_time_seconds": train_time + eval_time,
        "model_parameters": num_params,
        "flops": flops,
    }
    metrics_path = Path(output_dir) / "metrics.json"
    try:
        with open(metrics_path, "w") as f:
            json.dump({"metrics": metrics}, f, indent=2)
        print(f"Saved metrics to: {metrics_path}")
    except Exception as e:
        print(f"Warning: Could not save metrics: {e}")

    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Dataset:              {dataset}")
    print(f"Final Test Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"AUC:                  {auc:.4f}")
    print(f"Top-5 Accuracy:       {eval_results['top5_accuracy']:.4f}")
    print(f"Training Time:        {train_time:.2f} seconds")
    print(f"Evaluation Time:      {eval_time:.2f} seconds")
    print(f"Total Time:           {train_time + eval_time:.2f} seconds")
    print(f"Model Parameters:     {num_params:,}")
    if flops:
        print(f"FLOPs (MACs):         {flops:,}")
    print("=" * 70)

    return {
        "accuracy": accuracy,
        "top1_accuracy": accuracy,
        "top5_accuracy": eval_results["top5_accuracy"],
        "auc": auc,
        "train_time": train_time,
        "eval_time": eval_time,
        "total_time": train_time + eval_time,
        "num_params": num_params,
        "flops": flops,
        "config": config,
    }


if __name__ == "__main__":
    results = main()
