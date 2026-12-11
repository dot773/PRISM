"""Source train/validation datasets for distributed training (main_ddp.py)."""

import hashlib
import json
import os
from pathlib import Path

import torch
import torchvision
from loguru import logger
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_ROOT = os.environ.get("PRISM_DATA_ROOT", "data")
GENIMAGE_ROOT = os.environ.get(
    "PRISM_GENIMAGE_ROOT", os.path.join(DATA_ROOT, "GenImage")
)
PROGAN_ROOT = os.environ.get(
    "PRISM_PROGAN_ROOT", os.path.join(DATA_ROOT, "progan")
)

DATASETS = {
    "genimage": {
        "train_root": os.path.join(
            GENIMAGE_ROOT,
            "stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/train",
        ),
        "val_root": os.path.join(
            GENIMAGE_ROOT,
            "stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val",
        ),
    },
    "ojha": {
        "train_root": os.path.join(PROGAN_ROOT, "train"),
        "val_root": os.path.join(PROGAN_ROOT, "val"),
    },
    "drct": {
        "train_root": os.environ.get(
            "PRISM_DRCT_TRAIN_ROOT", os.path.join(DATA_ROOT, "drct_train")
        ),
        "val_root": os.environ.get(
            "PRISM_DRCT_VAL_ROOT", os.path.join(DATA_ROOT, "drct_val")
        ),
    },
    "drct_full": {
        # DRCT training recipe (paper protocol):
        #   Real: MSCOCO train2017
        #   Fake: SD v1.4 generations, SD v1.4 inpaintings, and SD v1.4
        #         reconstructions of real images.
        # Expected layout:
        #   drct_train_full/0_real            -> coco/train2017
        #   drct_train_full/1_fake/sd_inpaint -> DRCT-2M/images/stable-diffusion-inpainting/train2017
        #   drct_train_full/1_fake/sd14       -> DRCT-2M/images/stable-diffusion-v1-4/train2017
        #   drct_train_full/1_fake/fake_rec   -> DRCT-2M/fake_rec_images/stable-diffusion-v1-4/train2017
        "train_root": os.environ.get(
            "PRISM_DRCT_FULL_TRAIN_ROOT",
            os.path.join(DATA_ROOT, "drct_train_full"),
        ),
        "val_root": os.environ.get(
            "PRISM_DRCT_FULL_VAL_ROOT",
            os.path.join(DATA_ROOT, "drct_val_full"),
        ),
    },
}

MEAN = {
    "imagenet": [0.485, 0.456, 0.406],
    "clip": [0.48145466, 0.4578275, 0.40821073],
}

STD = {
    "imagenet": [0.229, 0.224, 0.225],
    "clip": [0.26862954, 0.26130258, 0.27577711],
}


class ForenSynths(Dataset):
    def __init__(self, root_dir, transform):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ["0_real", "1_fake"]
        self.data = []

        from concurrent.futures import ThreadPoolExecutor

        def process_path(root, filename):
            file_path = os.path.join(root, filename)
            if "0_real" in file_path:
                return (file_path, 0)
            if "1_fake" in file_path:
                return (file_path, 1)
            return None

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = []
            for root, _, files in os.walk(self.root_dir, followlinks=True):
                for filename in files:
                    futures.append(executor.submit(process_path, root, filename))

            for future in futures:
                result = future.result()
                if result is not None:
                    self.data.append(result)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_path, label = self.data[index]
        try:
            image = Image.open(img_path).convert("RGB")
            image = self.transform(image)
            return image, label
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {str(e)}")
            return torch.zeros(3, 224, 224), label


DRCT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _drct_component_paths(root):
    root = Path(root)
    if not root.is_dir():
        raise RuntimeError(f"missing DRCT split component: {root}")
    paths = sorted(
        (path.resolve() for path in root.iterdir()
         if path.is_file() and path.suffix.lower() in DRCT_IMAGE_EXTENSIONS),
        key=lambda path: path.name,
    )
    return paths


def _drct_partition(paths, phase, validation_fraction, seed):
    import numpy as np

    if phase not in ("train", "validation"):
        raise ValueError(f"unsupported DRCT split phase: {phase}")
    order = np.random.RandomState(int(seed)).permutation(len(paths))
    boundary = int(len(paths) * (1.0 - float(validation_fraction)))
    selected = order[:boundary] if phase == "train" else order[boundary:]
    return [paths[int(index)] for index in selected]


def _drct_record_sha256(role, paths, label):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{role}\0{path.name}\0{int(label)}\n".encode("utf-8"))
    return digest.hexdigest()


def build_drct_split_records(manifest_path, phase):
    """Rebuild and bind one deterministic train2017 DRCT split."""
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("schema_version") != "prism-drct-split-data-manifest-v1":
        raise RuntimeError("unexpected DRCT split data manifest schema")
    stored_hash = manifest.get("manifest_sha256")
    hash_payload = dict(manifest)
    hash_payload.pop("manifest_sha256", None)
    observed_hash = hashlib.sha256(json.dumps(
        hash_payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    if stored_hash != observed_hash:
        raise RuntimeError("DRCT split data manifest self-hash mismatch")
    if phase not in ("train", "validation"):
        raise ValueError(f"unsupported DRCT split phase: {phase}")

    records = []
    for role in manifest["component_order"]:
        component = manifest["components"][role]
        paths = _drct_component_paths(component["root"])
        if len(paths) != int(component["full_count"]):
            raise RuntimeError(f"DRCT component count drift: {role}")
        selected = _drct_partition(
            paths, phase, manifest["validation_fraction"],
            manifest["split_seed"],
        )
        if len(selected) != int(component[f"{phase}_count"]):
            raise RuntimeError(f"DRCT {phase} count drift: {role}")
        observed = _drct_record_sha256(role, selected, component["label"])
        if observed != component[f"{phase}_ordered_record_sha256"]:
            raise RuntimeError(f"DRCT {phase} identity drift: {role}")
        records.extend((str(path), int(component["label"])) for path in selected)

    if len(records) != int(manifest[f"{phase}_count"]):
        raise RuntimeError(f"DRCT aggregate {phase} count drift")
    return records


def _canonical_sha256(payload):
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _genimage_ordered_record_sha256(records):
    digest = hashlib.sha256()
    for item in records:
        digest.update(
            (
                f"{item['relative_path']}\0{item['resolved_path']}\0"
                f"{item['role']}\0{int(item['label'])}\0"
                f"{int(item['size_bytes'])}\0{item['content_sha256']}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def build_genimage_split_records(manifest_path, phase):
    """Load one explicit GenImage split manifest phase without scanning legacy or target roots."""
    manifest = json.loads(
        Path(manifest_path).read_text(),
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON constant: {value}")
        ),
    )
    schema = manifest.get("schema_version")
    supported_schemas = {
        "prism-genimage-split-data-manifest-v1",
        "prism-genimage-split-data-manifest-v2",
        "prism-genimage-split-data-manifest-v3",
    }
    if schema not in supported_schemas:
        raise RuntimeError("unexpected GenImage split data manifest schema")
    if (
        schema == "prism-genimage-split-data-manifest-v3"
        and manifest.get("correction_id") != "C-016C"
    ):
        raise RuntimeError("GenImage split data manifest correction id mismatch")
    stored_hash = manifest.get("manifest_sha256")
    hash_payload = dict(manifest)
    hash_payload.pop("manifest_sha256", None)
    if stored_hash != _canonical_sha256(hash_payload):
        raise RuntimeError("GenImage split data manifest self-hash mismatch")
    if phase not in ("train", "validation"):
        raise ValueError(f"unsupported GenImage split phase: {phase}")

    class_order = manifest.get("class_order")
    class_labels = manifest.get("class_labels")
    if (
        class_order != ["0_real", "1_fake"]
        or class_labels != {"0_real": 0, "1_fake": 1}
    ):
        raise RuntimeError("GenImage split data manifest class mapping mismatch")
    root = Path(manifest["training_root"]).resolve()
    phase_record = manifest.get("phases", {}).get(phase, {})
    raw_records = phase_record.get("records")
    if not isinstance(raw_records, list):
        raise RuntimeError(f"GenImage split {phase} records missing")

    expected_keys = {
        "relative_path",
        "resolved_path",
        "role",
        "label",
        "size_bytes",
        "content_sha256",
    }
    if schema in {
        "prism-genimage-split-data-manifest-v2",
        "prism-genimage-split-data-manifest-v3",
    }:
        expected_keys = expected_keys | {"canonical_representative"}
    records = []
    observed_counts = {role: 0 for role in class_order}
    observed_paths = set()
    for item in raw_records:
        if not isinstance(item, dict) or set(item) != expected_keys:
            raise RuntimeError(f"GenImage split malformed {phase} record")
        if (
            schema in {
                "prism-genimage-split-data-manifest-v2",
                "prism-genimage-split-data-manifest-v3",
            }
            and item["canonical_representative"] is not True
        ):
            raise RuntimeError(
                f"GenImage split manifest noncanonical {phase} representative"
            )
        relative = Path(item["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"GenImage split unsafe {phase} relative path")
        role = item["role"]
        label = item["label"]
        if role not in class_labels or label != class_labels[role]:
            raise RuntimeError(f"GenImage split {phase} role/label mismatch")
        if not relative.parts or relative.parts[0] != role:
            raise RuntimeError(f"GenImage split {phase} role/path mismatch")
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(
                f"GenImage split {phase} path escapes training root"
            ) from exc
        if str(path) != item["resolved_path"]:
            raise RuntimeError(f"GenImage split {phase} resolved identity drift")
        if not path.is_file():
            raise RuntimeError(f"GenImage split missing {phase} file: {path}")
        if path.stat().st_size != int(item["size_bytes"]):
            raise RuntimeError(f"GenImage split {phase} file-size drift: {path}")
        content_hash = item["content_sha256"]
        if (
            not isinstance(content_hash, str)
            or len(content_hash) != 64
            or any(character not in "0123456789abcdef" for character in content_hash)
        ):
            raise RuntimeError(f"GenImage split invalid {phase} content hash")
        if str(path) in observed_paths:
            raise RuntimeError(f"GenImage split duplicate {phase} resolved path")
        observed_paths.add(str(path))
        observed_counts[role] += 1
        records.append((str(path), int(label)))

    if len(raw_records) != int(phase_record.get("count", -1)):
        raise RuntimeError(f"GenImage split {phase} aggregate count drift")
    if observed_counts != phase_record.get("class_counts"):
        raise RuntimeError(f"GenImage split {phase} class-count drift")
    if _genimage_ordered_record_sha256(raw_records) != phase_record.get(
        "ordered_record_sha256"
    ):
        raise RuntimeError(f"GenImage split {phase} ordered identity drift")
    return records


class ExplicitPathDataset(Dataset):
    def __init__(self, records, transform):
        self.data = list(records)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        path, label = self.data[index]
        try:
            image = Image.open(path).convert("RGB")
            return self.transform(image), label
        except Exception as exc:
            logger.error(f"Error loading image {path}: {exc}")
            return torch.zeros(3, 224, 224), label


def judge_img(img, load_size):
    img_width, img_height = img.size
    if img_width < load_size or img_height < load_size:
        img = torchvision.transforms.Resize(
            (load_size, load_size), interpolation=InterpolationMode.BILINEAR
        )(img)
    return img


def train_augment(normalize, load_size):
    transform_list = [
        transforms.Lambda(lambda img: judge_img(img, load_size)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN[normalize], std=STD[normalize]),
    ]
    return transforms.Compose(transform_list)


def test_augment(normalize, load_size, perturbation=None):
    transform_list = []
    if perturbation is not None:
        transform_list.append(perturbation)
    transform_list.extend([
        transforms.Lambda(lambda img: judge_img(img, load_size)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN[normalize], std=STD[normalize]),
    ])
    return transforms.Compose(transform_list)


def build_training_datasets(args):
    """Build source train/validation datasets (no target data)."""
    dataset_cfg = DATASETS[args.dataset]
    drct_manifest_path = getattr(args, "drct_split_manifest", None)
    genimage_manifest_path = getattr(args, "genimage_split_manifest", None)
    if drct_manifest_path is not None and genimage_manifest_path is not None:
        raise RuntimeError("only one training split manifest may be supplied")
    if genimage_manifest_path is not None:
        if args.dataset != "genimage":
            raise RuntimeError(
                "--genimage_split_manifest requires --dataset genimage"
            )
        train_ds = ExplicitPathDataset(
            build_genimage_split_records(genimage_manifest_path, "train"),
            train_augment(args.normalize, args.loadSize),
        )
        val_ds = ExplicitPathDataset(
            build_genimage_split_records(
                genimage_manifest_path, "validation"
            ),
            test_augment(args.normalize, args.loadSize),
        )
    elif drct_manifest_path is not None:
        if args.dataset != "drct_full":
            raise RuntimeError("--drct_split_manifest requires --dataset drct_full")
        train_ds = ExplicitPathDataset(
            build_drct_split_records(drct_manifest_path, "train"),
            train_augment(args.normalize, args.loadSize),
        )
        val_ds = ExplicitPathDataset(
            build_drct_split_records(drct_manifest_path, "validation"),
            test_augment(args.normalize, args.loadSize),
        )
    else:
        train_ds = ForenSynths(
            dataset_cfg["train_root"],
            train_augment(args.normalize, args.loadSize),
        )
        val_ds = ForenSynths(
            dataset_cfg["val_root"],
            test_augment(args.normalize, args.loadSize),
        )

    # Target sets are never touched during source training.
    return train_ds, val_ds
