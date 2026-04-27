"""
Efficient CIFAR-10 DataLoader for GPU-based training.

This loader loads the entire CIFAR-10 dataset into GPU memory once and performs
all augmentation on GPU, making it extremely fast for training. Based on the
airbench approach optimized for time-to-96% accuracy.

Key features:
- Loads entire dataset into GPU memory (no disk I/O during training)
- All augmentation happens on GPU (vectorized operations)
- Supports infinite iteration with proper epoch boundaries
- Handles cross-epoch batches cleanly
- Deterministic randomness via seeds

Usage:
    from cifar_loader import CifarLoader
    
    # Create loader
    loader = CifarLoader(
        data_dir='cifar10',
        train=True,
        batch_size=1024,
        flip=True,
        translate=4,
        cutout=12
    )
    
    # Use in training loop
    for batch_indices, images, labels in loader:
        # images: [batch_size, 3, 32, 32] tensor on GPU (FP16)
        # labels: [batch_size] tensor on GPU
        outputs = model(images)
        loss = criterion(outputs, labels)
        # ... training step ...
"""

import os
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T


# CIFAR-10 normalization constants
CIFAR_MEAN = torch.tensor((0.4914, 0.4822, 0.4465))
CIFAR_STD = torch.tensor((0.2470, 0.2435, 0.2616))


def batch_flip_lr(inputs):
    """Randomly flip images left-to-right (50% probability)."""
    flip_mask = (torch.rand(len(inputs), device=inputs.device) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip_mask, inputs.flip(-1), inputs)


def batch_crop(images, crop_size):
    """
    Random crop from padded images.
    
    Args:
        images: [N, C, H+2*pad, W+2*pad] tensor
        crop_size: Size of crop (e.g., 32)
    
    Returns:
        [N, C, crop_size, crop_size] cropped images
    """
    r = (images.size(-1) - crop_size) // 2
    shifts = torch.randint(-r, r+1, size=(len(images), 2), device=images.device)
    images_out = torch.empty((len(images), 3, crop_size, crop_size), 
                             device=images.device, dtype=images.dtype)
    
    # Optimized cropping for different padding sizes
    if r <= 2:
        for sy in range(-r, r+1):
            for sx in range(-r, r+1):
                mask = (shifts[:, 0] == sy) & (shifts[:, 1] == sx)
                images_out[mask] = images[mask, :, r+sy:r+sy+crop_size, r+sx:r+sx+crop_size]
    else:
        images_tmp = torch.empty((len(images), 3, crop_size, crop_size+2*r), 
                                 device=images.device, dtype=images.dtype)
        for s in range(-r, r+1):
            mask = (shifts[:, 0] == s)
            images_tmp[mask] = images[mask, :, r+s:r+s+crop_size, :]
        for s in range(-r, r+1):
            mask = (shifts[:, 1] == s)
            images_out[mask] = images_tmp[mask, :, :, r+s:r+s+crop_size]
    
    return images_out


def make_random_square_masks(inputs, size):
    """Create random square masks for cutout augmentation."""
    n, c, h, w = inputs.shape
    
    # Random top-left corners
    corner_y = torch.randint(0, h-size+1, size=(n,), device=inputs.device)
    corner_x = torch.randint(0, w-size+1, size=(n,), device=inputs.device)
    
    # Create masks
    corner_y_dists = torch.arange(h, device=inputs.device).view(1, 1, h, 1) - corner_y.view(-1, 1, 1, 1)
    corner_x_dists = torch.arange(w, device=inputs.device).view(1, 1, 1, w) - corner_x.view(-1, 1, 1, 1)
    
    mask_y = (corner_y_dists >= 0) * (corner_y_dists < size)
    mask_x = (corner_x_dists >= 0) * (corner_x_dists < size)
    
    return mask_y * mask_x


def batch_cutout(inputs, size):
    """Apply cutout augmentation (random square masks set to zero)."""
    cutout_masks = make_random_square_masks(inputs, size)
    return inputs.masked_fill(cutout_masks, 0)


def set_random_state(seed, state):
    """Set random state deterministically for reproducibility."""
    if seed is None:
        import random
        torch.manual_seed(random.randint(0, 2**63))
    else:
        seed1 = 1000 * seed + state  # Don't do more than 1000 epochs
        torch.manual_seed(seed1)


class CifarLoader:
    """
    Efficient CIFAR-10 loader that loads data into GPU memory and performs
    all augmentation on GPU.
    
    Args:
        data_dir (str): Directory to store/load CIFAR-10 data
        train (bool): If True, load training set; else load test set
        batch_size (int): Batch size for training
        flip (bool): Apply random horizontal flip augmentation
        translate (int): Padding size for random translation (0 = no translation)
        cutout (int): Size of cutout square (0 = no cutout)
        altflip (bool): If True, use alternating flip per epoch (faster); 
                       else use random flip per image
        aug_seed (int): Seed for augmentation randomness (None = random)
        order_seed (int): Seed for data ordering (None = random)
        subset_mask (torch.Tensor): Optional boolean mask to subset the dataset
        device (str): Device to load data on ('cuda' or 'cuda:0')
    """
    
    def __init__(self, data_dir='cifar10', train=True, batch_size=500, 
                 flip=True, translate=4, cutout=12, altflip=True,
                 aug_seed=None, order_seed=None, subset_mask=None, device='cuda'):
        
        self.device = device
        self.batch_size = batch_size
        self.train = train
        self.altflip = altflip
        self.aug_seed = aug_seed
        self.order_seed = order_seed
        
        # Augmentation settings
        self.aug = {
            'flip': flip,
            'translate': translate,
            'cutout': cutout,
        }
        
        # Load or download CIFAR-10
        data_path = os.path.join(data_dir, 'train.pt' if train else 'test.pt')
        if not os.path.exists(data_path):
            print(f"Downloading CIFAR-10 to {data_dir}...")
            dset = torchvision.datasets.CIFAR10(data_dir, download=True, train=train)
            images = torch.tensor(dset.data)
            labels = torch.tensor(dset.targets)
            torch.save({
                'images': images, 
                'labels': labels, 
                'classes': dset.classes
            }, data_path)
        
        # Load data directly to GPU
        data = torch.load(data_path, map_location=device)
        self.images = data['images']
        self.labels = data['labels']
        self.classes = data['classes']
        
        # Preprocess: convert to FP16, channels-last format
        # It's faster to load+process uint8 data than preprocessed FP16
        self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(
            memory_format=torch.channels_last
        )
        
        # Normalization transform
        self.normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)
        
        # Subset mask (for active learning, curriculum learning, etc.)
        if subset_mask is not None:
            self.subset_mask = subset_mask.to(device)
        else:
            self.subset_mask = torch.ones(len(self.images), dtype=torch.bool, device=device)
    
    def __iter__(self):
        """
        Create an iterator that yields batches indefinitely.
        
        Yields:
            tuple: (batch_indices, images, labels)
                - batch_indices: [batch_size] indices of examples in batch
                - images: [batch_size, 3, 32, 32] FP16 tensor on GPU
                - labels: [batch_size] tensor on GPU
        """
        # Preprocess base images
        images0 = self.normalize(self.images)
        
        # Pre-flip for alternating flip strategy (if enabled)
        if self.aug['flip'] and self.altflip:
            set_random_state(self.aug_seed, 0)
            images0 = batch_flip_lr(images0)
        
        # Pre-pad for random translation
        pad = self.aug['translate']
        if pad > 0:
            images0 = F.pad(images0, (pad,)*4, 'reflect')
        
        labels0 = self.labels
        
        # Iterate forever
        epoch = 0
        num_examples = self.subset_mask.sum().item()
        current_pointer = num_examples  # Start at end to trigger new epoch
        batch_images = torch.empty(0, 3, 32, 32, dtype=images0.dtype, device=images0.device)
        batch_labels = torch.empty(0, dtype=labels0.dtype, device=images0.device)
        batch_indices = torch.empty(0, dtype=torch.long, device=images0.device)
        
        while True:
            # If we've exhausted the current epoch, start a new one
            if current_pointer >= num_examples:
                epoch += 1
                
                # Apply augmentation for this epoch
                set_random_state(self.aug_seed, epoch)
                
                # Random crop (if translation enabled)
                if pad > 0:
                    images1 = batch_crop(images0, 32)
                else:
                    images1 = images0
                
                # Flip augmentation
                if self.aug['flip']:
                    if self.altflip:
                        # Alternating flip: flip every other epoch
                        images1 = images1 if epoch % 2 == 0 else images1.flip(-1)
                    else:
                        # Random flip per image
                        images1 = batch_flip_lr(images1)
                
                # Cutout augmentation
                if self.aug['cutout'] > 0:
                    images1 = batch_cutout(images1, self.aug['cutout'])
                
                # Randomize data order
                set_random_state(self.order_seed, epoch)
                if self.train:
                    indices = torch.randperm(len(self.images), device=images0.device)
                else:
                    indices = torch.arange(len(self.images), device=images0.device)
                
                # Apply subset mask
                indices_subset = indices[self.subset_mask[indices]]
                current_pointer = 0
            
            # Build batch from remaining examples
            remaining_size = self.batch_size - len(batch_images)
            extra_indices = indices_subset[current_pointer:current_pointer+remaining_size]
            extra_images = images1[extra_indices]
            extra_labels = labels0[extra_indices]
            current_pointer += remaining_size
            
            # Accumulate into batch
            batch_indices = torch.cat([batch_indices, extra_indices])
            batch_images = torch.cat([batch_images, extra_images])
            batch_labels = torch.cat([batch_labels, extra_labels])
            
            # Yield when batch is full
            if len(batch_images) == self.batch_size:
                yield (batch_indices, batch_images, batch_labels)
                # Reset for next batch
                batch_images = torch.empty(0, 3, 32, 32, dtype=images0.dtype, device=images0.device)
                batch_labels = torch.empty(0, dtype=labels0.dtype, device=images0.device)
                batch_indices = torch.empty(0, dtype=torch.long, device=images0.device)
    
    def __len__(self):
        """Return number of examples in dataset."""
        return self.subset_mask.sum().item()


# Convenience function for quick setup
def get_cifar_loaders(data_dir='cifar10', batch_size=1024, 
                      flip=True, translate=4, cutout=12,
                      train_seed=None, device='cuda'):
    """
    Get train and test CIFAR-10 loaders with common settings.
    
    Args:
        data_dir: Directory for CIFAR-10 data
        batch_size: Batch size for training
        flip: Enable random horizontal flip
        translate: Padding for random translation
        cutout: Size of cutout square
        train_seed: Seed for augmentation (None = random)
        device: Device to load data on
    
    Returns:
        tuple: (train_loader, test_loader)
    """
    train_loader = CifarLoader(
        data_dir=data_dir,
        train=True,
        batch_size=batch_size,
        flip=flip,
        translate=translate,
        cutout=cutout,
        aug_seed=train_seed,
        order_seed=train_seed,
        device=device
    )
    
    test_loader = CifarLoader(
        data_dir=data_dir,
        train=False,
        batch_size=batch_size,
        flip=False,
        translate=0,
        cutout=0,
        device=device
    )
    
    return train_loader, test_loader


# Example usage
if __name__ == "__main__":
    # Example 1: Basic usage
    print("Example 1: Basic usage")
    loader = CifarLoader(
        data_dir='cifar10',
        train=True,
        batch_size=128,
        flip=True,
        translate=4,
        cutout=12
    )
    
    # Iterate through a few batches
    for i, (indices, images, labels) in enumerate(loader):
        print(f"Batch {i}: images shape={images.shape}, labels shape={labels.shape}")
        print(f"  Image dtype: {images.dtype}, Device: {images.device}")
        print(f"  Label range: {labels.min().item()} to {labels.max().item()}")
        if i >= 2:
            break
    
    print("\n" + "="*50)
    
    # Example 2: Using convenience function
    print("Example 2: Using convenience function")
    train_loader, test_loader = get_cifar_loaders(batch_size=256)
    
    print(f"Train loader length: {len(train_loader)}")
    print(f"Test loader length: {len(test_loader)}")
    
    # Get one batch
    indices, images, labels = next(iter(train_loader))
    print(f"Sample batch: {images.shape}, {labels.shape}")

