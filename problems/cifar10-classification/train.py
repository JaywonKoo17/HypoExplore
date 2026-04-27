"""
Main training script for CIFAR-10 classification.

This script loads the configuration and model, then trains and evaluates.

Usage:
    python train.py --config config_mymodel.py --model model.py
    
Or with defaults:
    python train.py
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from cifar_loader import get_cifar_loaders
from train_utils import train, evaluate


def load_module_from_file(file_path, module_name):
    """Load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_model_class(module):
    """Find the model class in a module.
    
    Tries in order:
    1. module.Model (standard name)
    2. Any class that is a subclass of torch.nn.Module (excluding nn.Module itself)
    
    Args:
        module: The loaded Python module
        
    Returns:
        The model class
        
    Raises:
        AttributeError: If no suitable model class is found
    """
    import torch.nn as nn
    import inspect
    
    # First, try the standard name
    if hasattr(module, 'Model'):
        return module.Model
    
    # Otherwise, find any nn.Module subclass defined in this module
    model_classes = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        # Check if it's a subclass of nn.Module and defined in this module
        if (issubclass(obj, nn.Module) and 
            obj is not nn.Module and
            obj.__module__ == module.__name__):
            model_classes.append((name, obj))
    
    if not model_classes:
        raise AttributeError(
            f"No model class found in module. "
            f"Expected 'Model' or any nn.Module subclass."
        )
    
    # If multiple classes found, prefer one with common model names
    preferred_names = ['Model', 'Net', 'Network', 'Classifier']
    for pref in preferred_names:
        for name, cls in model_classes:
            if pref.lower() in name.lower():
                print(f"  Found model class: {name}")
                return cls
    
    # Otherwise return the last defined class (usually the main model)
    name, cls = model_classes[-1]
    print(f"  Found model class: {name}")
    return cls


def main():
    parser = argparse.ArgumentParser(description='Train CIFAR-10 model')
    parser.add_argument('--config', type=str, default='config.py',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default='model.py',
                       help='Path to model file')
    args = parser.parse_args()
    
    # Load configuration
    print("="*70)
    print("Loading Configuration")
    print("="*70)
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        sys.exit(1)
    
    config_module = load_module_from_file(config_path, 'config_module')
    config = config_module.config
    
    print(f"Loaded: {config_path}")
    print(f"Experiment: {config.get('experiment_name', 'Unnamed')}")
    if 'notes' in config:
        print(f"Notes: {config['notes']}")
    print()
    
    # Display configuration
    print("Configuration:")
    print("-"*70)
    for key, value in config.items():
        print(f"  {key:25s} = {value}")
    print("="*70)
    print()
    
    # Load model
    print("Loading Model")
    print("="*70)
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    model_module = load_module_from_file(model_path, 'model_module')
    model_class = find_model_class(model_module)
    
    print(f"Loaded: {model_path}")
    print()
    
    # Create data loaders
    print("Loading CIFAR-10 Dataset")
    print("="*70)
    train_loader, test_loader = get_cifar_loaders(
        data_dir=config.get('data_dir', 'cifar10'),
        batch_size=config.get('batch_size', 1024),
        flip=config.get('flip', True),
        translate=config.get('translate', 4),
        cutout=config.get('cutout', 12),
        device='cuda'
    )
    print(f"Train examples: {len(train_loader)}")
    print(f"Test examples: {len(test_loader)}")
    print()
    
    # Create model
    print("Creating Model")
    print("="*70)
    model = model_class(config=config)
    
    # Apply model settings
    if config.get('use_half_precision', True):
        model = model.half()
    
    # Check CUDA_VISIBLE_DEVICES to see which GPU is available
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')
    print(f"CUDA_VISIBLE_DEVICES: {cuda_visible}")
    
    # Move model to GPU
    model = model.cuda()
    
    # Print which GPU device is actually being used
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_id)
        print(f"Using GPU: {device_id} ({device_name})")
    else:
        print("Warning: CUDA not available, model will run on CPU")
    
    if config.get('channels_last', True):
        model = model.to(memory_format=torch.channels_last)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_class.__name__}")
    print(f"Parameters: {num_params:,}")
    
    # Compute FLOPs using torchinfo
    flops = None
    model_summary_str = None
    try:
        from torchinfo import summary
        # Create dummy input for CIFAR-10 (batch_size=1, 3 channels, 32x32)
        dummy_input_size = (1, 3, 32, 32)
        
        # Temporarily convert model to float32 for torchinfo compatibility
        model_for_summary = model.float()
        summary_result = summary(
            model_for_summary, 
            input_size=dummy_input_size,
            col_names=["input_size", "output_size", "num_params", "mult_adds"],
            verbose=0
        )
        flops = summary_result.total_mult_adds
        model_summary_str = str(summary_result)
        
        # Convert back to half precision if needed
        if config.get('use_half_precision', True):
            model = model.half()
        
        print(f"FLOPs (MACs):     {flops:,}")
    except ImportError:
        print("Note: torchinfo not installed, skipping FLOPs computation")
    except Exception as e:
        print(f"Note: Could not compute FLOPs: {e}")

    # Generate model computation graph using torchviz if enabled
    # Check both config and environment variable
    save_model_graph = config.get('save_model_graph', False) or os.environ.get('SAVE_MODEL_GRAPH') == '1'
    if save_model_graph:
        print("Generating Model Computation Graph")
        print("-"*70)
        try:
            from torchviz import make_dot

            # Use float32 for visualization (torchviz may have issues with half precision)
            model_for_viz = model.float()
            dummy_input = torch.randn(1, 3, 32, 32).cuda()

            # Forward pass to capture computation graph
            output = model_for_viz(dummy_input)

            # Generate computation graph visualization
            dot = make_dot(output, params=dict(model_for_viz.named_parameters()))

            # Save as PNG
            graph_path = Path(output_dir) / "model_graph"
            dot.render(graph_path, format='png', cleanup=True)
            print(f"Saved model graph to: {graph_path}.png")

            # Convert back to half precision if needed
            if config.get('use_half_precision', True):
                model = model.half()

        except ImportError:
            print("torchviz not installed. Install with: pip install torchviz")
            print("Also requires graphviz: sudo apt-get install graphviz")
        except Exception as e:
            print(f"Could not generate model graph: {e}")
        print()

    print()
    
    # Create config object for train_utils
    class ConfigObj:
        pass
    
    config_obj = ConfigObj()
    for key, value in config.items():
        setattr(config_obj, key, value)
    
    # Get output directory from environment (set by experiment runner)
    output_dir = os.environ.get('EXPERIMENT_OUTPUT_DIR', str(Path(args.config).parent))
    
    # Train model
    print("Starting Training")
    print("="*70)
    train_start = time.time()
    history = train(model, train_loader, test_loader, config_obj)
    train_time = time.time() - train_start
    
    print()
    print(f"Total training time: {train_time:.2f} seconds")
    print()
    
    # Save training curves
    training_curves = {
        "train_loss": history.get('train_loss', []),
        "train_acc": history.get('train_acc', []),
        "test_acc": history.get('test_acc', []),
        "epoch_times": history.get('epoch_times', []),
        "learning_rates": history.get('learning_rates', []),
    }
    curves_path = Path(output_dir) / "training_curves.json"
    try:
        with open(curves_path, "w") as f:
            json.dump(training_curves, f, indent=2)
        print(f"Saved training curves to: {curves_path}")
    except Exception as e:
        print(f"Warning: Could not save training curves: {e}")
    
    # Final evaluation with detailed metrics
    print()
    print("Final Evaluation")
    print("="*70)
    eval_results, eval_time = evaluate(
        model, 
        test_loader, 
        config_obj, 
        verbose=True,
        save_errors=True,
        output_dir=output_dir
    )
    
    # Extract top-1 accuracy for backward compatibility
    accuracy = eval_results["top1_accuracy"]

    # Generate attention heatmaps if requested
    generate_heatmaps = os.environ.get('GENERATE_HEATMAPS') == '1'
    if generate_heatmaps and eval_results.get("misclassified_samples"):
        try:
            from train_utils import generate_heatmap_visualizations
            num_hm = int(os.environ.get('NUM_HEATMAP_SAMPLES', '5'))
            heatmap_results = generate_heatmap_visualizations(
                model=model,
                test_images=test_loader.normalize(test_loader.images),
                raw_images=test_loader.images,
                test_labels=test_loader.labels,
                misclassified_samples=eval_results["misclassified_samples"],
                output_dir=output_dir,
                max_samples=num_hm,
            )
            print(f"Generated heatmaps for {len(heatmap_results.get('samples', []))} samples")
        except Exception as e:
            print(f"Warning: Heatmap generation failed: {e}")

    # Save model summary if available
    if model_summary_str:
        summary_path = Path(output_dir) / "model_summary.txt"
        try:
            with open(summary_path, "w") as f:
                f.write(model_summary_str)
            print(f"Saved model summary to: {summary_path}")
        except Exception as e:
            print(f"Warning: Could not save model summary: {e}")
    
    # Save detailed evaluation results
    detailed_results = {
        "experiment_name": config.get('experiment_name', 'Unnamed'),
        "top1_accuracy": eval_results["top1_accuracy"],
        "top5_accuracy": eval_results["top5_accuracy"],
        "per_class_accuracy": eval_results["per_class_accuracy"],
        "per_class_correct": eval_results.get("per_class_correct", {}),
        "per_class_total": eval_results.get("per_class_total", {}),
        "confusion_matrix": eval_results["confusion_matrix"],
        "total_samples": eval_results["total_samples"],
        "total_correct_top1": eval_results["total_correct_top1"],
        "total_correct_top5": eval_results["total_correct_top5"],
        "total_misclassified": eval_results["total_misclassified"],
        "tta_level": eval_results["tta_level"],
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
        print(f"Saved detailed evaluation to: {eval_path}")
    except Exception as e:
        print(f"Warning: Could not save detailed evaluation: {e}")
    
    # Print final summary
    print()
    print("="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Experiment:           {config.get('experiment_name', 'Unnamed')}")
    print(f"Final Test Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Top-5 Accuracy:       {eval_results['top5_accuracy']:.4f} ({eval_results['top5_accuracy']*100:.2f}%)")
    print(f"Training Time:        {train_time:.2f} seconds")
    print(f"Evaluation Time:      {eval_time:.2f} seconds")
    print(f"Total Time:           {train_time + eval_time:.2f} seconds")
    print(f"Model Parameters:     {num_params:,}")
    if flops:
        print(f"FLOPs (MACs):         {flops:,}")
    print("="*70)
    
    # Return results (useful for automated experiments)
    return {
        'accuracy': accuracy,
        'top1_accuracy': eval_results["top1_accuracy"],
        'top5_accuracy': eval_results["top5_accuracy"],
        'per_class_accuracy': eval_results["per_class_accuracy"],
        'train_time': train_time,
        'eval_time': eval_time,
        'total_time': train_time + eval_time,
        'num_params': num_params,
        'flops': flops,
        'config': config
    }


if __name__ == '__main__':
    results = main()
