import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class AugmentedDataset(Dataset):
    """
    Wraps any dataset that returns (image, label) with image in [-1, 1] tanh space.

    Augmentations applied in order:
      1. RandomCrop        — shifts the patch grid on every iteration
      2. RandomHorizontalFlip
      3. ColorJitter       — mild brightness / contrast / saturation / hue
      4. GaussianBlur      — very mild, kernel 3x3
      5. RandomRotation    — tiny angle so the same pixels never land in the same spots
    """

    def __init__(
        self,
        base_dataset: Dataset,
        crop_size: int   = 224,
        p_flip: float    = 0.5,
        # ColorJitter — operates in [0,1] so we convert temporarily
        jitter_brightness: float = 0.2,
        jitter_contrast:   float = 0.2,
        jitter_saturation: float = 0.2,
        jitter_hue:        float = 0.05,
        # GaussianBlur
        blur_kernel: int         = 3,
        blur_sigma: tuple        = (0.1, 0.5),
        # Rotation
        max_rotation: float      = 5.0,
    ):
        self.base         = base_dataset
        self.crop_size    = crop_size
        self.p_flip       = p_flip
        self.blur_kernel  = blur_kernel
        self.blur_sigma   = blur_sigma
        self.max_rotation = max_rotation

        import torchvision.transforms as T
        self.jitter = T.ColorJitter(
            brightness = jitter_brightness,
            contrast   = jitter_contrast,
            saturation = jitter_saturation,
            hue        = jitter_hue,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        # img: (C, H, W) float32 in [-1, 1]

        # 1. Random crop
        i, j, h, w = torch.randint(0, img.shape[-2] - self.crop_size + 1, (1,)).item(), \
                     torch.randint(0, img.shape[-1] - self.crop_size + 1, (1,)).item(), \
                     self.crop_size, self.crop_size
        img = TF.crop(img, i, j, h, w)

        # 2. Horizontal flip
        if random.random() < self.p_flip:
            img = TF.hflip(img)

        # 3. Color jitter — ColorJitter expects [0, 1]
        img = img.mul(0.5).add(0.5)
        img = self.jitter(img)
        img = img.sub(0.5).mul(2.0)

        # 4. Gaussian blur
        sigma = random.uniform(*self.blur_sigma)
        img = TF.gaussian_blur(img, kernel_size=self.blur_kernel, sigma=sigma)

        # 5. Small rotation — fill with 0.0 (mid-grey in tanh space)
        angle = random.uniform(-self.max_rotation, self.max_rotation)
        img = TF.rotate(img, angle, fill=0.0)

        return img, label
