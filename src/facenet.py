"""FaceNet (Inception-ResNet-v1) pretrained on VGGFace2: a CNN trained for face IDENTITY.

Model definition adapted from facenet-pytorch by Tim Esler (MIT License,
https://github.com/timesler/facenet-pytorch). It's vendored here rather than
pip-installed because that package pins an old PyTorch version. The weights
(20180402-114759-vggface2.pt) were converted by facenet-pytorch from David
Sandberg's TensorFlow FaceNet, trained on VGGFace2 (~9,000 identities).

Expected input: 160x160 RGB face crops, standardized as (pixel - 127.5) / 128.
Output: 512-dim embedding. Same person -> high cosine similarity; different
people -> low. That's the property ImageNet ConvNeXt lacked.

    uv run python -m src.facenet check     # download weights, verify they loaded correctly
"""

import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config

WEIGHTS_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
WEIGHTS_PATH = config.OUTPUT_DIR / "models" / "facenet-vggface2.pt"
FACENET_SIZE = 160
# (pixel/255 - 0.5) / (128/255) == (pixel - 127.5) / 128, FaceNet's "fixed image standardization".
FACENET_MEAN = (0.5, 0.5, 0.5)
FACENET_STD = (128 / 255, 128 / 255, 128 / 255)


# ---------------------------------------------------------------------------
# Building blocks (names must match the pretrained state_dict exactly)
# ---------------------------------------------------------------------------
class BasicConv2d(nn.Module):
    """Conv -> BatchNorm -> ReLU."""

    def __init__(self, in_planes, out_planes, kernel_size, stride, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_planes, eps=0.001, momentum=0.1, affine=True)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Block35(nn.Module):
    """Inception-ResNet-A: parallel branches, concatenated, added back to the input (residual)."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(256, 32, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(256, 32, 1, 1), BasicConv2d(32, 32, 3, 1, 1))
        self.branch2 = nn.Sequential(BasicConv2d(256, 32, 1, 1), BasicConv2d(32, 32, 3, 1, 1),
                                     BasicConv2d(32, 32, 3, 1, 1))
        self.conv2d = nn.Conv2d(96, 256, 1, 1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1)
        return self.relu(self.conv2d(out) * self.scale + x)


class Block17(nn.Module):
    """Inception-ResNet-B."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.branch0 = BasicConv2d(896, 128, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(896, 128, 1, 1), BasicConv2d(128, 128, (1, 7), 1, (0, 3)),
                                     BasicConv2d(128, 128, (7, 1), 1, (3, 0)))
        self.conv2d = nn.Conv2d(256, 896, 1, 1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = torch.cat((self.branch0(x), self.branch1(x)), 1)
        return self.relu(self.conv2d(out) * self.scale + x)


class Block8(nn.Module):
    """Inception-ResNet-C."""

    def __init__(self, scale=1.0, no_relu=False):
        super().__init__()
        self.scale = scale
        self.no_relu = no_relu
        self.branch0 = BasicConv2d(1792, 192, 1, 1)
        self.branch1 = nn.Sequential(BasicConv2d(1792, 192, 1, 1), BasicConv2d(192, 192, (1, 3), 1, (0, 1)),
                                     BasicConv2d(192, 192, (3, 1), 1, (1, 0)))
        self.conv2d = nn.Conv2d(384, 1792, 1, 1)
        if not no_relu:
            self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        out = torch.cat((self.branch0(x), self.branch1(x)), 1)
        out = self.conv2d(out) * self.scale + x
        return out if self.no_relu else self.relu(out)


class Mixed_6a(nn.Module):
    """Reduction block: halves spatial size, 256 -> 896 channels."""

    def __init__(self):
        super().__init__()
        self.branch0 = BasicConv2d(256, 384, 3, 2)
        self.branch1 = nn.Sequential(BasicConv2d(256, 192, 1, 1), BasicConv2d(192, 192, 3, 1, 1),
                                     BasicConv2d(192, 256, 3, 2))
        self.branch2 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1)


class Mixed_7a(nn.Module):
    """Reduction block: halves spatial size, 896 -> 1792 channels."""

    def __init__(self):
        super().__init__()
        self.branch0 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 384, 3, 2))
        self.branch1 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 256, 3, 2))
        self.branch2 = nn.Sequential(BasicConv2d(896, 256, 1, 1), BasicConv2d(256, 256, 3, 1, 1),
                                     BasicConv2d(256, 256, 3, 2))
        self.branch3 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)), 1)


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------
class InceptionResnetV1(nn.Module):
    """FaceNet backbone. forward() returns the 512-dim BatchNorm'd embedding (NOT L2-normalized).

    Two views of the same output, used for different purposes:
      - embedding as returned (standardized by last_bn, norm ~ sqrt(512)): input to our
        linear head, like standardized covariates in a regression;
      - F.normalize(embedding): unit length, for cosine-similarity verification.
    """

    def __init__(self):
        super().__init__()
        self.conv2d_1a = BasicConv2d(3, 32, 3, 2)
        self.conv2d_2a = BasicConv2d(32, 32, 3, 1)
        self.conv2d_2b = BasicConv2d(32, 64, 3, 1, 1)
        self.maxpool_3a = nn.MaxPool2d(3, stride=2)
        self.conv2d_3b = BasicConv2d(64, 80, 1, 1)
        self.conv2d_4a = BasicConv2d(80, 192, 3, 1)
        self.conv2d_4b = BasicConv2d(192, 256, 3, 2)
        self.repeat_1 = nn.Sequential(*[Block35(scale=0.17) for _ in range(5)])
        self.mixed_6a = Mixed_6a()
        self.repeat_2 = nn.Sequential(*[Block17(scale=0.10) for _ in range(10)])
        self.mixed_7a = Mixed_7a()
        self.repeat_3 = nn.Sequential(*[Block8(scale=0.20) for _ in range(5)])
        self.block8 = Block8(no_relu=True)
        self.avgpool_1a = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.6)
        self.last_linear = nn.Linear(1792, 512, bias=False)
        self.last_bn = nn.BatchNorm1d(512, eps=0.001, momentum=0.1, affine=True)

    def forward(self, x):
        for layer in [self.conv2d_1a, self.conv2d_2a, self.conv2d_2b, self.maxpool_3a, self.conv2d_3b,
                      self.conv2d_4a, self.conv2d_4b, self.repeat_1, self.mixed_6a, self.repeat_2,
                      self.mixed_7a, self.repeat_3, self.block8, self.avgpool_1a, self.dropout]:
            x = layer(x)
        return self.last_bn(self.last_linear(x.flatten(1)))


def load_facenet() -> InceptionResnetV1:
    """Pretrained FaceNet (VGGFace2). The original 8,631-identity classifier ('logits.*') is dropped."""
    if not WEIGHTS_PATH.exists():
        WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading FaceNet weights (~112 MB) to {WEIGHTS_PATH.relative_to(config.PROJECT_ROOT)}")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("logits.")}
    model = InceptionResnetV1()
    model.load_state_dict(state, strict=True)  # strict: every remaining tensor must match by name and shape
    return model


def check() -> None:
    """Load the weights, then test the defining property on our own data: same friend ->
    higher cosine similarity than different friends. Uses data/facenet/ crops."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from src.face_id import face_datasets

    model = load_facenet().eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded FaceNet: {n_params / 1e6:.1f}M parameters, all pretrained weights matched.")
    ds = face_datasets(train_augment=False)["train"]
    with torch.no_grad():
        emb = torch.cat([model(x) for x, _ in torch.utils.data.DataLoader(ds, batch_size=32)])
    unit = F.normalize(emb, dim=1).numpy()
    labels = np.array(ds.targets)
    sim = unit @ unit.T
    i, j = np.triu_indices(len(labels), k=1)
    same = labels[i] == labels[j]
    print(f"Cosine similarity between training faces ({len(labels)} images):")
    print(f"  same friend:      median {np.median(sim[i, j][same]):.2f}  ({same.sum()} pairs)")
    print(f"  different friends: median {np.median(sim[i, j][~same]):.2f}  ({(~same).sum()} pairs)")
    print(f"  AUROC same-vs-different: {roc_auc_score(same, sim[i, j]):.3f}  "
          "(0.5 = no identity signal; ImageNet ConvNeXt features would be the comparison)")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["check"]:
        check()
    else:
        print(__doc__)
