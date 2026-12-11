"""
Test-time perturbations for the robustness study (Sec. 4.5 of the paper).

Each perturbation is applied to the raw PIL image at its original resolution,
BEFORE the standard test transform (resize / center crop / normalize), to
every real and fake test image. Neither perturbation is seen during training.

- JPEG compression with quality q in {95, 90, 75, 50}
- Gaussian blur with standard deviation sigma in {1, 2, 3, 4}
"""

import io
from PIL import Image, ImageFilter


class JPEGCompression:
    """Encode to JPEG at the given quality with PIL, then decode."""

    def __init__(self, quality=75):
        self.quality = quality

    def __call__(self, img):
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert('RGB').copy()


class GaussianBlurPerturbation:
    """PIL Gaussian filter; PIL's ``radius`` is the standard deviation."""

    def __init__(self, sigma=2.0):
        self.sigma = sigma

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(radius=self.sigma))


def build_perturbation(name, param=None):
    """Return a callable perturbation, or None for 'none'."""
    if name is None or name == 'none':
        return None
    if name == 'jpeg':
        return JPEGCompression(quality=int(param) if param is not None else 75)
    if name == 'blur':
        return GaussianBlurPerturbation(sigma=float(param) if param is not None else 2.0)
    raise ValueError(f"Unknown perturbation: {name}")


def perturbation_tag(name, param):
    """Short string tag for result filenames, e.g. 'jpeg-50'."""
    if name is None or name == 'none':
        return 'clean'
    return f"{name}-{param}"
