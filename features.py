"""Extract image descriptors with a frozen ResNet-18. No label files are read here."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models import resnet18

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
WEIGHTS = "resnet18-f37072fd.pth"
DIGEST = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
CATEGORIES = ("hazelnut", "zipper")
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]


def backbone():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / WEIGHTS
    if not path.exists():
        urlretrieve("https://download.pytorch.org/models/" + WEIGHTS, path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Invalid model checksum. Remove {path} and retry.")
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def files(root, group):
    if group == "cluster":
        paths = sorted((root / "Cluster/dataset").glob("*.png"))
        counts = [len(paths)]
        expected = [600]
    else:
        folder = root / "Image_Anomaly_Detection" / group
        parts = [sorted((folder / d).glob("*.png")) for d in ("train/good", "train/bad", "test")]
        paths = sum(parts, [])
        counts = list(map(len, parts))
        expected = [200, 50, 55 if group == "hazelnut" else 47]
    if counts != expected:
        raise ValueError(f"{root}/{group}: expected {expected} PNGs, got {counts}")
    return paths


def read_image(path, size):
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def extract(root, group, refresh=False):
    paths = files(root, group)
    names = [p.relative_to(root).as_posix() for p in paths]
    # A content key prevents silently reusing descriptors for changed inputs.
    key = sha256(b"resnet18-v1-224-320-avg3-v1")
    hashes = []
    for path, name in zip(paths, names):
        digest = sha256(path.read_bytes()).hexdigest()
        hashes.append(digest)
        key.update((name + digest).encode())
    if group != "cluster" and set(hashes[:250]) & set(hashes[250:]):
        raise ValueError(f"Identical files in train and test for {group}")
    cache = CACHE / f"{group}-{key.hexdigest()[:16]}.npz"
    if cache.exists() and not refresh:
        with np.load(cache) as data:
            return paths, data["global_x"], data["extra"]
    model = backbone()
    size = 224 if group == "cluster" else 320
    vectors, extras = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(paths), 12):
            batch = torch.stack(list(pool.map(lambda p: read_image(p, size), paths[i:i+12])))
            x = (batch - MEAN) / STD
            x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            a = model.layer2(model.layer1(x))
            b = model.layer3(a)
            vectors.append(F.normalize(model.layer4(b).mean((2, 3))))
            if group == "cluster":
                extras.append(F.normalize(F.adaptive_avg_pool2d(batch, 16).flatten(1)))
            else:
                # Both scales have a 20 x 20 grid after local smoothing.
                parts = [F.normalize(F.avg_pool2d(t, 3, stride, 1)) for t, stride in [(a, 2), (b, 1)]]
                patches = F.normalize(torch.cat(parts, dim=1))
                extras.append(patches.flatten(2).transpose(1, 2).contiguous())
            if i % 120 == 0:
                print(group, i, "/", len(paths), flush=True)
    global_x, extra = torch.cat(vectors).numpy(), torch.cat(extras).numpy()
    np.savez(cache, global_x=global_x, extra=extra)
    return paths, global_x, extra


if __name__ == "__main__":
    torch.set_num_threads(6)
    for group in ("cluster", *CATEGORIES):
        print(group, [x.shape for x in extract(HERE.parent, group)[1:]], flush=True)
