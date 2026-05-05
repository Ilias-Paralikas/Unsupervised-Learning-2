import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class AugmentedDataset(Dataset):
    """
    Wraps any dataset that returns (image, label) with image in [-1, 1] tanh space.

    Always returns (input_img, target_img, label).

    Geometric augmentations (crop, flip, rotation) are applied identically to
    both input and target so they stay spatially aligned.

    Appearance augmentations (color jitter, gaussian blur) are applied ONLY to
    the input — the target keeps the original colours.  This forces the encoder
    to learn colour/brightness-invariant features: it must reconstruct the true
    appearance from a shifted input.

    When enabled=False both output images are the unmodified original.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        enabled: bool    = True,
        crop_size: int   = 224,
        p_flip: float    = 0.5,
        jitter_brightness: float = 0.2,
        jitter_contrast:   float = 0.2,
        jitter_saturation: float = 0.2,
        jitter_hue:        float = 0.05,
        blur_kernel: int         = 3,
        blur_sigma: tuple        = (0.1, 0.5),
        max_rotation: float      = 5.0,
    ):
        self.base         = base_dataset
        self.enabled      = enabled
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

        if not self.enabled:
            return img, img, label

        # ── Geometric augmentations — applied to both input and target ────────

        # 1. Random crop (same region for both)
        i = torch.randint(0, img.shape[-2] - self.crop_size + 1, (1,)).item()
        j = torch.randint(0, img.shape[-1] - self.crop_size + 1, (1,)).item()
        img = TF.crop(img, i, j, self.crop_size, self.crop_size)

        # target branches off here — same crop, no appearance changes
        target = img.clone()

        # 2. Horizontal flip (same decision for both)
        if random.random() < self.p_flip:
            img    = TF.hflip(img)
            target = TF.hflip(target)

        # 3. Small rotation (same angle for both)
        angle  = random.uniform(-self.max_rotation, self.max_rotation)
        img    = TF.rotate(img,    angle, fill=0.0)
        target = TF.rotate(target, angle, fill=0.0)

        # ── Appearance augmentations — input only ─────────────────────────────

        # 4. Color jitter (ColorJitter expects [0, 1])
        img = img.mul(0.5).add(0.5)
        img = self.jitter(img)
        img = img.sub(0.5).mul(2.0)

        # 5. Gaussian blur
        sigma = random.uniform(*self.blur_sigma)
        if sigma > 0:
            img = TF.gaussian_blur(img, kernel_size=self.blur_kernel, sigma=sigma)

        return img, target, label
