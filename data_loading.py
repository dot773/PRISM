"""Dataset loading for GenImage, Ojha/UFD, and DRCT-2M.

Dataset locations are configured with environment variables so the released
code contains no machine- or user-specific paths. See README.md.
"""

import os
import hashlib
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random

# Dataset path configuration. Relative defaults are intentionally portable.
DATA_ROOT = os.environ.get("PRISM_DATA_ROOT", "data")
GENIMAGE_ROOT = os.environ.get(
    "PRISM_GENIMAGE_ROOT", os.path.join(DATA_ROOT, "GenImage")
)
PROGAN_ROOT = os.environ.get(
    "PRISM_PROGAN_ROOT", os.path.join(DATA_ROOT, "progan")
)
CNN_SYNTH_ROOT = os.environ.get(
    "PRISM_CNN_SYNTH_ROOT", os.path.join(DATA_ROOT, "CNN_synth_testset")
)
UFD_TEST_ROOT = os.environ.get(
    "PRISM_UFD_ROOT", os.path.join(DATA_ROOT, "UniversalFakeDetect_test")
)
DRCT_ROOT = os.environ.get(
    "PRISM_DRCT_ROOT", os.path.join(DATA_ROOT, "DRCT-2M")
)

# GenImage sub-dataset mapping
GENIMAGE_SUBDIRS = {
    "Midjourney": "Midjourney/imagenet_midjourney",
    "stable_diffusion_v_1_4": "stable_diffusion_v_1_4/imagenet_ai_0419_sdv4",
    "stable_diffusion_v_1_5": "stable_diffusion_v_1_5/imagenet_ai_0424_sdv5",
    "ADM": "ADM/imagenet_ai_0508_adm",
    "GLIDE": "GLIDE/imagenet_glide",
    "Wukong": "Wukong/imagenet_ai_0424_wukong",
    "VQDM": "VQDM/imagenet_ai_0419_vqdm",
    "BigGAN": "BigGAN/imagenet_ai_0419_biggan",
}

# DRCT-2M benchmark generators. The evaluation protocol has 16 primary
# conditions and three optional supplemental inpainting conditions.
#
# Source structure:
#   Non-DR images: DRCT-2M/images/{generator}/val2017/*.{png,jpg}
#   DR (reconstruction): {DR_MSCOCO_ROOT}/{dr_dir}/val2017/*.png
#     where dr_dir ∈ {"full_inpainting", "full_inpainting2", "full_inpainting_xl"}
#   Real source: MSCOCO val2017 (must be supplied separately via args.coco_val_root).
DR_MSCOCO_ROOT = os.environ.get(
    "PRISM_DR_ROOT", os.path.join(DATA_ROOT, "DR", "MSCOCO")
)

# Primary 16-condition vocabulary.
DRCT_PRIMARY_CONDITIONS = [
    "ldm-text2im-large-256",
    "stable-diffusion-v1-4",
    "stable-diffusion-v1-5",
    "stable-diffusion-2-1",
    "stable-diffusion-xl-base-1.0",
    "stable-diffusion-xl-refiner-1.0",
    "sd-turbo",
    "sdxl-turbo",
    "lcm-lora-sdv1-5",
    "lcm-lora-sdxl",
    "sd-controlnet-canny",
    "sd21-controlnet-canny",
    "controlnet-canny-sdxl-1.0",
    "stable-diffusion-v1-4-DR",
    "stable-diffusion-2-1-DR",
    "stable-diffusion-xl-1.0-DR",
]

# Three inpainting conditions; together with the 16 primary conditions they
# form the 19-condition DRCT-19 protocol of the paper (--include_supplemental).
DRCT_SUPPLEMENTAL_CONDITIONS = [
    "stable-diffusion-inpainting",
    "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
]

# Mapping from DR-condition display name to directory under DR_MSCOCO_ROOT.
DR_CONDITION_TO_DIR = {
    "stable-diffusion-v1-4-DR": "full_inpainting",
    "stable-diffusion-2-1-DR": "full_inpainting2",
    "stable-diffusion-xl-1.0-DR": "full_inpainting_xl",
}

# Mapping from primary non-DR condition display name → generator directory
# name under DRCT-2M/images/. Most names are identity; SDXL-Refiner lives
# under the AIGC_MSCOCO/ prefix of the DRCT-2M release.
IMAGE_CONDITION_TO_DIR = {
    "ldm-text2im-large-256": "ldm-text2im-large-256",
    "stable-diffusion-v1-4": "stable-diffusion-v1-4",
    "stable-diffusion-v1-5": "stable-diffusion-v1-5",
    "stable-diffusion-2-1": "stable-diffusion-2-1",
    "stable-diffusion-xl-base-1.0": "stable-diffusion-xl-base-1.0",
    # SDXL-Refiner lives under the AIGC_MSCOCO subdirectory.
    "stable-diffusion-xl-refiner-1.0": "AIGC_MSCOCO/stable-diffusion-xl-refiner-1.0",
    "sd-turbo": "sd-turbo",
    "sdxl-turbo": "sdxl-turbo",
    "lcm-lora-sdv1-5": "lcm-lora-sdv1-5",
    "lcm-lora-sdxl": "lcm-lora-sdxl",
    "sd-controlnet-canny": "sd-controlnet-canny",
    "sd21-controlnet-canny": "sd21-controlnet-canny",
    "controlnet-canny-sdxl-1.0": "controlnet-canny-sdxl-1.0",
    # supplemental inpainting conditions (gated by args.include_supplemental)
    "stable-diffusion-inpainting": "stable-diffusion-inpainting",
    "stable-diffusion-2-inpainting": "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1":
        "stable-diffusion-xl-1.0-inpainting-0.1",
}


def _drct_condition_kind(name):
    """Return one of ("dr", "image", "supplemental"). Raises on unknown name."""
    if name in DR_CONDITION_TO_DIR:
        return "dr"
    if name in DRCT_SUPPLEMENTAL_CONDITIONS:
        return "supplemental"
    if name in DRCT_PRIMARY_CONDITIONS:
        return "image"
    raise ValueError(f"unknown DRCT condition: {name!r}")


def _drct_condition_fake_dir(name):
    """Resolve the on-disk fake-images directory for one DRCT condition.

    Does not check existence; the loader warns at build time if missing.
    """
    kind = _drct_condition_kind(name)
    if kind == "dr":
        return os.path.join(DR_MSCOCO_ROOT, DR_CONDITION_TO_DIR[name], "val2017")
    # image + supplemental both live under DRCT-2M/images/{gen}/val2017/.
    return os.path.join(DRCT_ROOT, "images", IMAGE_CONDITION_TO_DIR[name], "val2017")


# Ojha diffusion test set mapping
OJHA_DIFFUSION_TESTS = [
    "dalle", "glide_100_10", "glide_100_27", "glide_50_27",
    "guided", "ldm_100", "ldm_200", "ldm_200_cfg"
]

# Canonical name vocabulary for --drct_generators validation and
# required_test_set_names. Total = primary 16 + supplemental 3 = 19.
DRCT_TEST_NAMES = tuple(
    list(DRCT_PRIMARY_CONDITIONS) + list(DRCT_SUPPLEMENTAL_CONDITIONS)
)


def evaluation_sample_cap(args):
    """Return one validated balanced per-set cap for diagnostic evaluation."""
    general_cap = getattr(args, 'eval_max_per_set', None)
    legacy_drct_cap = getattr(args, 'drct_max_per_set', None)
    if (general_cap is not None and legacy_drct_cap is not None
            and int(general_cap) != int(legacy_drct_cap)):
        raise ValueError(
            "conflicting --eval_max_per_set and --drct_max_per_set values"
        )

    cap = general_cap if general_cap is not None else legacy_drct_cap
    if cap is None:
        return None
    if isinstance(cap, bool) or int(cap) != cap or int(cap) < 2 or int(cap) % 2:
        raise ValueError("evaluation sample cap must be a positive even integer")
    return int(cap)


def named_subset_seed(base_seed, set_name):
    """Derive a stable set-specific seed independent of evaluation RNG."""
    payload = f"{int(base_seed)}\0{set_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 63)


def declared_sample_identity(set_name, sample_index, path, label):
    """Hash one ordered declared sample identity for cross-arm pairing."""
    payload = (
        f"{set_name}\0{int(sample_index)}\0{os.path.abspath(str(path))}\0"
        f"{int(label)}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ordered_sample_identity_hash(sample_ids):
    """Hash an ordered sample-id sequence without hiding ordering changes."""
    return hashlib.sha256(
        ''.join(f"{sample_id}\n" for sample_id in sample_ids).encode('ascii')
    ).hexdigest()


def required_test_set_names(args):
    """Resolve the exact canonical set list for one evaluation invocation.

    For DRCT, the primary 16 conditions are always enabled; the three
    supplemental inpainting conditions are opt-in via
    args.include_supplemental (default False). `args.drct_generators`
    may name any subset of the RESOLVED vocabulary; naming an
    excluded supplemental condition without --include_supplemental
    is treated as an unknown name.
    """
    if args.dataset == "genimage":
        return list(GENIMAGE_SUBDIRS)
    if args.dataset == "ojha":
        return list(OJHA_DIFFUSION_TESTS)
    if args.dataset not in ("drct", "drct_full"):
        raise ValueError(f"Unknown dataset: {args.dataset}")

    include_supplemental = bool(getattr(args, 'include_supplemental', False))
    if include_supplemental:
        resolved_vocab = list(DRCT_PRIMARY_CONDITIONS) + list(DRCT_SUPPLEMENTAL_CONDITIONS)
    else:
        resolved_vocab = list(DRCT_PRIMARY_CONDITIONS)

    requested = getattr(args, 'drct_generators', None)
    if requested is None:
        return list(resolved_vocab)

    requested_names = [name.strip() for name in requested.split(',') if name.strip()]
    if not requested_names:
        raise ValueError("--drct_generators must contain at least one set name")
    if len(requested_names) != len(set(requested_names)):
        raise ValueError("--drct_generators contains duplicate set names")

    unknown = sorted(set(requested_names) - set(resolved_vocab))
    if unknown:
        # Distinguish "in the 19-name vocabulary but supplemental not
        # enabled" from "truly unknown" for a better error message.
        supplemental_but_disabled = sorted(
            set(unknown) & set(DRCT_SUPPLEMENTAL_CONDITIONS)
        )
        truly_unknown = sorted(set(unknown) - set(DRCT_SUPPLEMENTAL_CONDITIONS))
        parts = []
        if supplemental_but_disabled:
            parts.append(
                f"supplemental condition(s) named without --include_supplemental: "
                f"{supplemental_but_disabled}"
            )
        if truly_unknown:
            parts.append(f"unknown DRCT set names: {truly_unknown}")
        raise ValueError("; ".join(parts))

    selected = set(requested_names)
    return [name for name in resolved_vocab if name in selected]


def _validate_named_test_collection(collection, required_names, size_of, kind):
    """Fail closed on a missing, unexpected, or empty named set collection."""
    required_names = list(required_names)
    actual_names = list(collection)
    missing = [name for name in required_names if name not in collection]
    unexpected = [name for name in actual_names if name not in required_names]

    sizes = {}
    empty = []
    for name in actual_names:
        size = int(size_of(collection[name]))
        sizes[name] = size
        if size <= 0:
            empty.append(name)

    failures = []
    if missing:
        failures.append(f"missing={missing}")
    if unexpected:
        failures.append(f"unexpected={unexpected}")
    if empty:
        failures.append(f"empty={empty}")
    if failures:
        raise RuntimeError(
            f"invalid {kind} test-set collection: " + "; ".join(failures)
        )

    return {name: sizes[name] for name in required_names}


def validate_test_dataset_map(test_datasets, required_names):
    return _validate_named_test_collection(
        test_datasets, required_names, len, "dataset"
    )


def validate_test_loader_map(test_loaders, required_names):
    def loader_dataset_size(loader):
        if not hasattr(loader, 'dataset'):
            raise RuntimeError("test loader has no dataset for sample-count audit")
        return len(loader.dataset)

    return _validate_named_test_collection(
        test_loaders, required_names, loader_dataset_size, "loader"
    )


# ============================================================
# Transforms
# ============================================================
from torchvision.transforms import InterpolationMode
from PIL import ImageFile
import torchvision
ImageFile.LOAD_TRUNCATED_IMAGES = True


class JudgeImgTransform:
    """Resize image only if smaller than load_size. Picklable (no lambda)."""
    def __init__(self, load_size):
        self.load_size = load_size

    def __call__(self, img):
        img_width, img_height = img.size
        if img_width < self.load_size or img_height < self.load_size:
            img = torchvision.transforms.Resize(
                (self.load_size, self.load_size),
                interpolation=InterpolationMode.BILINEAR
            )(img)
        return img


def get_train_transform(image_size=224, load_size=256):
    """Train transform: resize if smaller than load_size, RandomCrop(224), flip, CLIP normalization."""
    return transforms.Compose([
        JudgeImgTransform(load_size),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])


def get_test_transform(image_size=224, load_size=256, perturbation=None):
    """Test transform: [perturbation] -> resize if smaller than load_size -> CenterCrop(224) -> normalize.

    `perturbation` is an optional callable applied to the raw PIL image BEFORE resize/crop.
    Used for robustness evaluation (JPEG, blur, resize, noise).
    """
    ops = []
    if perturbation is not None:
        ops.append(perturbation)
    ops.extend([
        JudgeImgTransform(load_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])
    return transforms.Compose(ops)


# ============================================================
# Dataset Classes
# ============================================================
class BinaryImageDataset(Dataset):
    """Generic binary classification dataset (real=0, fake=1)."""

    def __init__(self, real_dirs, fake_dirs, transform=None, max_samples=None,
                 subset_seed=None):
        self.transform = transform
        self.samples = []

        # Collect real images (label=0)
        for d in real_dirs:
            if os.path.exists(d):
                imgs = self._get_images(d)
                self.samples.extend([(img, 0) for img in imgs])

        # Collect fake images (label=1)
        for d in fake_dirs:
            if os.path.exists(d):
                imgs = self._get_images(d)
                self.samples.extend([(img, 1) for img in imgs])

        # Balance and limit samples if specified
        if max_samples is not None:
            real_samples = [(p, l) for p, l in self.samples if l == 0]
            fake_samples = [(p, l) for p, l in self.samples if l == 1]
            n = min(max_samples // 2, len(real_samples), len(fake_samples))
            if subset_seed is None:
                # Preserve the historical behavior outside registered capped
                # evaluation protocols.
                random.shuffle(real_samples)
                random.shuffle(fake_samples)
            else:
                real_samples.sort(key=lambda item: item[0])
                fake_samples.sort(key=lambda item: item[0])
                subset_rng = random.Random(int(subset_seed))
                subset_rng.shuffle(real_samples)
                subset_rng.shuffle(fake_samples)
            self.samples = real_samples[:n] + fake_samples[:n]

        print(f"  Dataset loaded: {len(self.samples)} samples "
              f"(real: {sum(1 for _, l in self.samples if l == 0)}, "
              f"fake: {sum(1 for _, l in self.samples if l == 1)})")

    def _get_images(self, directory):
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        images = []
        for root, dirs, files in os.walk(directory, followlinks=False):
            dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
            for f in files:
                if os.path.splitext(f)[1].lower() in exts:
                    images.append(os.path.join(root, f))
        return images

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as exc:
            raise RuntimeError(f"failed to load declared sample: {img_path}") from exc

        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# Dataset Builders
# ============================================================
def build_genimage_train(args):
    """Build GenImage training set (SDv1.4 train split)."""
    print("[Data] Building GenImage training set (SDv1.4)...")
    base = os.path.join(GENIMAGE_ROOT, GENIMAGE_SUBDIRS["stable_diffusion_v_1_4"])
    real_dirs = [os.path.join(base, "train", "0_real")]
    fake_dirs = [os.path.join(base, "train", "1_fake")]
    load_size = getattr(args, 'loadSize', 256)
    transform = get_train_transform(args.image_size, load_size)
    return BinaryImageDataset(real_dirs, fake_dirs, transform)


def build_genimage_val(args):
    """Build GenImage validation set (SDv1.4 val split)."""
    print("[Data] Building GenImage validation set (SDv1.4)...")
    base = os.path.join(GENIMAGE_ROOT, GENIMAGE_SUBDIRS["stable_diffusion_v_1_4"])
    real_dirs = [os.path.join(base, "val", "0_real")]
    fake_dirs = [os.path.join(base, "val", "1_fake")]
    load_size = getattr(args, 'loadSize', 256)
    transform = get_test_transform(args.image_size, load_size)
    return BinaryImageDataset(real_dirs, fake_dirs, transform)


def build_genimage_test(args):
    """Build GenImage test sets (all 8 generators).

    If args has `perturbation` set (e.g. 'jpeg', 'blur'), applies it to all test images
    before the standard transform — for robustness evaluation.
    """
    perturbation = None
    perturb_name = getattr(args, 'perturbation', None)
    if perturb_name and perturb_name != 'none':
        from networks.perturbations import build_perturbation
        perturb_param = getattr(args, 'perturb_param', None)
        perturbation = build_perturbation(perturb_name, perturb_param)
        print(f"[Data] Applying perturbation: {perturb_name}={perturb_param}")

    print("[Data] Building GenImage test sets...")
    test_datasets = {}
    max_per_set = evaluation_sample_cap(args)
    subset_base_seed = int(getattr(args, 'eval_subset_seed', 20260714))
    load_size = getattr(args, 'loadSize', 256)
    transform = get_test_transform(args.image_size, load_size, perturbation=perturbation)

    for name, subdir in GENIMAGE_SUBDIRS.items():
        base = os.path.join(GENIMAGE_ROOT, subdir)
        real_dirs = [os.path.join(base, "val", "0_real")]
        fake_dirs = [os.path.join(base, "val", "1_fake")]
        print(f"  Loading test set: {name}")
        subset_seed = (
            named_subset_seed(subset_base_seed, name)
            if max_per_set is not None else None
        )
        test_datasets[name] = BinaryImageDataset(
            real_dirs, fake_dirs, transform, max_samples=max_per_set,
            subset_seed=subset_seed,
        )

    return test_datasets


def build_ojha_train(args):
    """Build the UniversalFakeDetect source set: the ForenSynths ProGAN
    training split (progan/train, 20 LSUN categories)."""
    print("[Data] Building Ojha training set (ForenSynths ProGAN train split)...")
    real_dirs = []
    fake_dirs = []

    # Support both direct and one-level nested ProGAN layouts.
    progan_train = os.path.join(PROGAN_ROOT, "train")
    if not os.path.exists(progan_train):
        raise FileNotFoundError(
            f"ProGAN training set not found at {progan_train}. "
            "Expected 20 categories × {{0_real, 1_fake}} following the ForenSynths structure."
        )

    def _scan(root):
        added = 0
        for cat in sorted(os.listdir(root)):
            cat_path = os.path.join(root, cat)
            if not os.path.isdir(cat_path):
                continue
            real_path = os.path.join(cat_path, "0_real")
            fake_path = os.path.join(cat_path, "1_fake")
            has_real = os.path.isdir(real_path)
            has_fake = os.path.isdir(fake_path)
            if has_real or has_fake:
                if has_real:
                    real_dirs.append(real_path)
                if has_fake:
                    fake_dirs.append(fake_path)
                added += 1
        return added

    found = _scan(progan_train)
    if found == 0:
        nested = os.path.join(progan_train, "progan")
        if os.path.isdir(nested):
            found = _scan(nested)
        if found == 0:
            raise FileNotFoundError(
                f"ProGAN train categories not found under {progan_train} "
                f"or {progan_train}/progan/. Expected <category>/{{0_real, 1_fake}} structure."
            )

    print(f"  Found {len(real_dirs)} real dirs and {len(fake_dirs)} fake dirs across categories")
    transform = get_train_transform(args.image_size)
    return BinaryImageDataset(real_dirs, fake_dirs, transform)


def build_ojha_val(args):
    """Build Ojha validation set (subset of ProGAN)."""
    print("[Data] Building Ojha validation set...")
    real_dirs = []
    fake_dirs = []

    # Use ProGAN val split
    val_base = os.path.join(PROGAN_ROOT, "val", "progan")
    if os.path.exists(val_base):
        for category in sorted(os.listdir(val_base)):
            cat_path = os.path.join(val_base, category)
            if os.path.isdir(cat_path):
                fake_dirs.append(cat_path)

    # Real images from CNN_synth progan
    progan_synth = os.path.join(CNN_SYNTH_ROOT, "progan")
    if os.path.exists(progan_synth):
        for category in sorted(os.listdir(progan_synth)):
            real_path = os.path.join(progan_synth, category, "0_real")
            if os.path.exists(real_path):
                real_dirs.append(real_path)

    transform = get_test_transform(args.image_size)
    return BinaryImageDataset(real_dirs, fake_dirs, transform, max_samples=10000)


def build_ojha_test(args):
    """Build Ojha test sets (diffusion models from UniversalFakeDetect_test).

    Each generator directory must contain ``0_real`` and ``1_fake``.
    """
    perturbation = None
    perturb_name = getattr(args, 'perturbation', None)
    if perturb_name and perturb_name != 'none':
        from networks.perturbations import build_perturbation
        perturb_param = getattr(args, 'perturb_param', None)
        perturbation = build_perturbation(perturb_name, perturb_param)
        print(f"[Data] Applying perturbation: {perturb_name}={perturb_param}")

    print("[Data] Building Ojha test sets (UniversalFakeDetect_test)...")
    test_datasets = {}
    max_per_set = evaluation_sample_cap(args)
    subset_base_seed = int(getattr(args, 'eval_subset_seed', 20260714))
    load_size = getattr(args, 'loadSize', 256)
    transform = get_test_transform(args.image_size, load_size, perturbation=perturbation)

    for test_name in OJHA_DIFFUSION_TESTS:
        base = os.path.join(UFD_TEST_ROOT, test_name)
        if not os.path.exists(base):
            print(f"  WARNING: {base} not found, skipping {test_name}")
            continue
        real_dirs = [os.path.join(base, "0_real")]
        fake_dirs = [os.path.join(base, "1_fake")]
        print(f"  Loading test set: {test_name}")
        subset_seed = (
            named_subset_seed(subset_base_seed, test_name)
            if max_per_set is not None else None
        )
        test_datasets[test_name] = BinaryImageDataset(
            real_dirs, fake_dirs, transform, max_samples=max_per_set,
            subset_seed=subset_seed,
        )

    return test_datasets


# ============================================================
# DRCT-2M Benchmark Dataset
# ============================================================
class DRCTBenchmarkDataset(Dataset):
    """DRCT-2M evaluation dataset for one generator variant.

    Layout:
        DRCT-2M/
            images/{generator}/val2017/{img_basename}.{png,jpg}      <-- fake
            fake_rec_images/{generator}/val2017/{img_basename}.{png,jpg} <-- fake (reconstruction)
        MSCOCO/
            val2017/{img_basename}.jpg                               <-- real (paired by basename)

    For each fake image, we look up the same-basename real image in
    coco_val_root. Unmatched fakes are dropped (counted but skipped).
    Real images are the same set across conditions (paired sampling), so
    every condition is balanced and shares the same real images.
    """

    def __init__(self, fake_dir, coco_val_root, transform=None, max_samples=None,
                 subset_seed=None):
        self.transform = transform
        self.samples = []  # list of (path, label)

        if not os.path.exists(fake_dir):
            print(f"  WARNING: fake dir not found: {fake_dir}")
            self.samples = []
            return
        if not os.path.exists(coco_val_root):
            raise FileNotFoundError(
                f"COCO val2017 root not found at {coco_val_root}. "
                "Pass --coco_val_root pointing to the directory containing the COCO val images."
            )

        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        fakes = []
        for f in os.listdir(fake_dir):
            if os.path.splitext(f)[1].lower() in exts:
                fakes.append(os.path.join(fake_dir, f))
        fakes.sort()

        # Build a basename-stem -> path index for COCO real images.
        # COCO val2017 filenames look like '000000000139.jpg'.
        real_index = {}
        for f in os.listdir(coco_val_root):
            stem, ext = os.path.splitext(f)
            if ext.lower() in exts:
                real_index[stem] = os.path.join(coco_val_root, f)

        # Pair fakes with reals by stem. Samples follow the canonical order
        # used in the paper: all paired real images, then all fake images,
        # evaluated without shuffling.
        paired = 0
        unmatched = 0
        paired_samples = []
        for fp in fakes:
            stem = os.path.splitext(os.path.basename(fp))[0]
            if stem in real_index:
                paired_samples.append((real_index[stem], fp))
                paired += 1
            else:
                unmatched += 1

        if max_samples is not None and len(paired_samples) * 2 > max_samples:
            if subset_seed is not None:
                subset_rng = random.Random(int(subset_seed))
                subset_rng.shuffle(paired_samples)
            paired_samples = paired_samples[:max_samples // 2]

        # Keep balanced and real-first after any seeded pair selection.
        real_samples = [(real_path, 0) for real_path, _ in paired_samples]
        fake_samples = [(fake_path, 1) for _, fake_path in paired_samples]

        self.samples = real_samples + fake_samples

        print(f"  Dataset loaded: {len(self.samples)} samples "
              f"(paired={paired}, unmatched fakes={unmatched})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as exc:
            raise RuntimeError(f"failed to load declared sample: {img_path}") from exc
        if self.transform:
            img = self.transform(img)
        return img, label


def build_drct_test(args):
    """Build DRCT-2M test sets over the primary 16-condition vocabulary
    (plus optional supplemental-3 when args.include_supplemental is True).

    Required args:
        args.coco_val_root  -- path to MSCOCO val2017 directory (real source)
    Optional args:
        args.drct_generators     -- comma-separated canonical condition subset
                                    (default: all resolved-vocab conditions)
        args.drct_max_per_set    -- cap per-set sample count (default: None)
        args.include_supplemental -- include 3 supplemental inpainting
                                    conditions (default: False)

    On-disk routing:
        - "image" conditions read from DRCT-2M/images/{IMAGE_CONDITION_TO_DIR[name]}/val2017/
        - "dr" conditions read from {DR_MSCOCO_ROOT}/{DR_CONDITION_TO_DIR[name]}/val2017/.
        - "supplemental" conditions read from DRCT-2M/images/{IMAGE_CONDITION_TO_DIR[name]}/val2017/.
    """
    perturbation = None
    perturb_name = getattr(args, 'perturbation', None)
    if perturb_name and perturb_name != 'none':
        from networks.perturbations import build_perturbation
        perturb_param = getattr(args, 'perturb_param', None)
        perturbation = build_perturbation(perturb_name, perturb_param)
        print(f"[Data] Applying perturbation: {perturb_name}={perturb_param}")

    coco_val_root = getattr(args, 'coco_val_root', None)
    if not coco_val_root:
        raise ValueError("--coco_val_root is required for DRCT evaluation (real source = MSCOCO val2017).")

    required_names = list(required_test_set_names(args))

    max_per_set = evaluation_sample_cap(args)
    subset_base_seed = int(getattr(args, 'eval_subset_seed', 20260714))

    print(f"[Data] Building DRCT-2M test sets (real source: {coco_val_root})...")
    print(f"[Data] Resolved DRCT vocabulary: {len(required_names)} condition(s) "
          f"(supplemental={'on' if getattr(args, 'include_supplemental', False) else 'off'})")
    test_datasets = {}
    load_size = getattr(args, 'loadSize', 256)
    transform = get_test_transform(args.image_size, load_size, perturbation=perturbation)

    for name in required_names:
        fake_dir = _drct_condition_fake_dir(name)
        kind = _drct_condition_kind(name)
        print(f"  Loading DRCT test set: {name}  [kind={kind}, path={fake_dir}]")
        ds = DRCTBenchmarkDataset(fake_dir, coco_val_root, transform=transform,
                                  max_samples=max_per_set,
                                  subset_seed=(
                                      named_subset_seed(subset_base_seed, name)
                                      if max_per_set is not None else None
                                  ))
        if len(ds) > 0:
            test_datasets[name] = ds

    return test_datasets


# ============================================================
# DataLoader Builders
# ============================================================
def get_dataloaders(args):
    """Build source train/validation loaders for single-node training."""

    if args.dataset == "genimage":
        train_ds = build_genimage_train(args)
        val_ds = build_genimage_val(args)
    elif args.dataset == "ojha":
        train_ds = build_ojha_train(args)
        val_ds = build_ojha_val(args)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    dl_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    dl_val = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    return dl_train, dl_val


def create_test_dataloaders(args):
    """Build test loaders: canonical order, no shuffling, batch size B = --eval_batch_size."""
    required_names = required_test_set_names(args)
    if args.dataset == "genimage":
        test_datasets = build_genimage_test(args)
    elif args.dataset == "ojha":
        test_datasets = build_ojha_test(args)
    elif args.dataset in ("drct", "drct_full"):
        test_datasets = build_drct_test(args)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    validate_test_dataset_map(test_datasets, required_names)

    dl_test = {}
    for name in required_names:
        ds = test_datasets[name]
        dl_test[name] = DataLoader(
            ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
    validate_test_loader_map(dl_test, required_names)
    return dl_test
