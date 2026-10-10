"""CIFAR-10 loading, normalization, batching and augmentation.

Mirrors the data pipeline of the authors' code (github.com/mansheej/data_diet, data_diet/data.py):
per-channel normalization, reflect padding by 4, one random crop offset per batch
(tf.image.random_crop on a 4-D batch), independent left-right flips per image, and batches drawn
from a reshuffled (sub)set with the incomplete tail dropped.
"""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
ARCHIVE_NAME = "cifar-10-binary.tar.gz"
# Size and SHA-256 from TFDS (tensorflow_datasets/url_checksums/cifar10.txt), the source the
# authors loaded CIFAR-10 from; MD5 from the official page (cs.toronto.edu/~kriz/cifar.html).
ARCHIVE_SIZE = 170_052_171
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"

TRAIN_MEMBERS = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
TEST_MEMBERS = ["cifar-10-batches-bin/test_batch.bin"]
RECORD_BYTES = 1 + 3 * 32 * 32
NUM_CLASSES = 10

# The authors' normalize_cifar10_images, in [0, 255] units.
MEAN_RGB = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32) * 255
STD_RGB = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32) * 255


def _digests(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def verify_archive(path: Path) -> None:
    size = path.stat().st_size
    if size != ARCHIVE_SIZE:
        raise ValueError(f"{path}: size {size}, expected {ARCHIVE_SIZE}")
    sha, md5 = _digests(path)
    if sha != ARCHIVE_SHA256 or md5 != ARCHIVE_MD5:
        raise ValueError(f"{path}: sha256 {sha} / md5 {md5} do not match the published checksums")


def download(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / ARCHIVE_NAME
    if not archive.exists():
        part = root / (ARCHIVE_NAME + ".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(archive)
    verify_archive(archive)
    return archive


def parse_records(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse CIFAR-10 binary records: <1 x label><1024 R><1024 G><1024 B>, rows in row-major order."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size % RECORD_BYTES != 0:
        raise ValueError(f"{arr.size} bytes is not a multiple of the record size {RECORD_BYTES}")
    arr = arr.reshape(-1, RECORD_BYTES)
    labels = arr[:, 0].astype(np.int64)
    if labels.max() >= NUM_CLASSES:
        raise ValueError(f"label {labels.max()} out of range")
    images = arr[:, 1:].reshape(-1, 3, 32, 32).copy()
    return images, labels


def _read_members(archive: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    # Members are read in memory; nothing from the archive is written to disk.
    with tarfile.open(archive, "r:gz") as tar:
        for name in names:
            member = tar.getmember(name)
            if not member.isfile():
                raise ValueError(f"{name} is not a regular file in {archive}")
            fileobj = tar.extractfile(member)
            if fileobj is None:
                raise ValueError(f"cannot read {name} from {archive}")
            x, y = parse_records(fileobj.read())
            xs.append(x)
            ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def load_cifar10(root: Path) -> dict[str, np.ndarray]:
    """Return uint8 images (N, 3, 32, 32) and int64 labels for the train and test splits."""
    root = Path(root)
    cache = root / "cifar10_uint8.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        archive = download(root)
        x_train, y_train = _read_members(archive, TRAIN_MEMBERS)
        x_test, y_test = _read_members(archive, TEST_MEMBERS)
        data = {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}
        np.savez(cache, **data)
    expected = {"x_train": (50_000, 3, 32, 32), "x_test": (10_000, 3, 32, 32)}
    for key, shape in expected.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} has shape {data[key].shape}, expected {shape}")
    for key, per_class in (("y_train", 5_000), ("y_test", 1_000)):
        counts = np.bincount(data[key], minlength=NUM_CLASSES)
        if not np.all(counts == per_class):
            raise ValueError(f"{key} class counts {counts.tolist()}, expected {per_class} each")
    return data


def normalize(x_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(x_uint8).to(device=device, dtype=torch.float32)
    mean = torch.from_numpy(MEAN_RGB).to(device).view(1, 3, 1, 1)
    std = torch.from_numpy(STD_RGB).to(device).view(1, 3, 1, 1)
    return (x - mean) / std


def batch_indices(subset: np.ndarray, steps: int, batch_size: int, seed: int):
    """Yield (step, indices) for steps 1..steps, as the authors' train_batches.

    The subset is reshuffled whenever the next batch would run past its end, so the incomplete
    tail of each pass is dropped and every pass sees floor(len(subset) / batch_size) batches.
    """
    if len(subset) < batch_size:
        raise ValueError(
            f"subset of {len(subset)} examples is smaller than one batch ({batch_size})"
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(subset)
    start = 0
    for step in range(1, steps + 1):
        if start + batch_size > len(order):
            order = rng.permutation(subset)
            start = 0
        yield step, order[start : start + batch_size]
        start += batch_size


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Reflect-pad by 4, crop 32x32 at one offset shared by the batch, flip each image with p=0.5."""
    b, _, h, w = x.shape
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy, dx = torch.randint(0, 9, (2,), generator=gen).tolist()
    out = padded[:, :, dy : dy + h, dx : dx + w]
    flip = (torch.rand(b, generator=gen) < 0.5).to(x.device).view(b, 1, 1, 1)
    return torch.where(flip, out.flip(3), out)
