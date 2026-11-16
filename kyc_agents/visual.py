"""
Agent 1 - visual (face-crop Vision Transformer) deepfake agent.

Model classes between the BEGIN/END markers are copied VERBATIM from notebook411a8122c2.ipynb
(PatchEmbedding, TransformerBlock, CustomViT from the base cells; drop_path, TransformerBlockDP,
ConvStemPatchEmbedding, CustomViTv2 from the "Model V2" cell; FlipTTA from the final-eval cell).
Do not edit them: the saved weights only load into this exact architecture.

Input pipeline = pre-processed.ipynb exactly: sample frames (step = total_frames // 30),
MTCNN(image_size=224, margin=20, keep_all=False, select_largest=True), crop written as JPEG
via MTCNN's save_path (PIL default quality) - training images were JPEG files, so we do the
same here. Then Resize(224) -> ToTensor -> ImageNet Normalize (notebook `eval_transform`).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

try:
    from .base import Agent          # imported as part of the kyc_agents package
except ImportError:                  # run directly: python visual.py video.mp4
    from base import Agent

import zipfile, os

src = "models/agent1_custom_vit_v2_best"          # the folder
dst = "models/agent1_custom_vit_v2_best.pt"       # rebuilt file

with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:   # STORED = no compression, as PyTorch writes it
    for root, _, files in os.walk(src):
        for f in files:
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, os.path.dirname(src) or "."))

MODELS_DIR = Path(__file__).resolve().parent / "models"
CHECKPOINT_NAME = "agent1_custom_vit_v2_best.pt"
V1_CHECKPOINT_NAME = "agent1_custom_vit_best.pt"
METADATA_NAME = "agent1_visual_metadata.json"   # see export cell: aggregation + threshold

# --- constants from pre-processed.ipynb / notebook Cell 3 (eval_transform) -----------------
MAX_FRAMES = 30
FACE_IMAGE_SIZE = 224
FACE_MARGIN = 20
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

# --------------------------------------------------------------------------------------
# BEGIN verbatim notebook model code
# --------------------------------------------------------------------------------------

class PatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=192
    ):
        super().__init__()

        assert image_size % patch_size == 0

        self.num_patches = (
            image_size // patch_size
        ) ** 2

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):

        # [B, 3, 224, 224]
        x = self.projection(x)

        # [B, 192, 14, 14]
        x = x.flatten(2)

        # [B, 192, 196]
        x = x.transpose(1, 2)

        # [B, 196, 192]
        return x


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embed_dim=192,
        num_heads=6,
        mlp_ratio=4,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            embed_dim
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(
            embed_dim
        )

        hidden_dim = (
            embed_dim * mlp_ratio
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                embed_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                embed_dim
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        # Self-attention
        normalized = self.norm1(x)

        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False
        )

        x = x + attention_output

        # Feed-forward network
        x = x + self.mlp(
            self.norm2(x)
        )

        return x


class CustomViT(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=6,
        mlp_ratio=4,
        dropout=0.1
    ):
        super().__init__()

        # ----------------------------------------------------
        # Patch embedding
        # ----------------------------------------------------

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )

        num_patches = (
            self.patch_embed.num_patches
        )

        # ----------------------------------------------------
        # CLS token
        # ----------------------------------------------------

        self.cls_token = nn.Parameter(
            torch.zeros(
                1,
                1,
                embed_dim
            )
        )

        # ----------------------------------------------------
        # Positional embedding
        # ----------------------------------------------------

        self.pos_embedding = nn.Parameter(
            torch.zeros(
                1,
                num_patches + 1,
                embed_dim
            )
        )

        # ----------------------------------------------------
        # Transformer blocks
        # ----------------------------------------------------

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(depth)
        ])

        # ----------------------------------------------------
        # Final normalization
        # ----------------------------------------------------

        self.norm = nn.LayerNorm(
            embed_dim
        )

        # ----------------------------------------------------
        # Binary classification head
        # ----------------------------------------------------

        self.classifier = nn.Linear(
            embed_dim,
            1
        )

        self._initialize_weights()

    def _initialize_weights(self):

        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02
        )

        nn.init.trunc_normal_(
            self.pos_embedding,
            std=0.02
        )

        nn.init.xavier_uniform_(
            self.classifier.weight
        )

        nn.init.zeros_(
            self.classifier.bias
        )

    def forward(self, x):

        # x:
        # [B, 3, 224, 224]

        x = self.patch_embed(x)

        # x:
        # [B, 196, 192]

        batch_size = x.size(0)

        cls_tokens = self.cls_token.expand(
            batch_size,
            -1,
            -1
        )

        # Add CLS token
        x = torch.cat(
            [cls_tokens, x],
            dim=1
        )

        # [B, 197, 192]

        # Add positional information
        x = x + self.pos_embedding

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.norm(x)

        # CLS token
        cls_output = x[:, 0]

        # Classification
        logits = self.classifier(
            cls_output
        )

        return logits.squeeze(1)

def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty(x.shape[0], 1, 1).bernoulli_(keep)
    return x * mask / keep


class TransformerBlockDP(TransformerBlock):
    def __init__(self, *args, drop_path_rate=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.drop_path_rate = drop_path_rate

    def forward(self, x):
        n = self.norm1(x)
        a, _ = self.attention(n, n, n, need_weights=False)
        x = x + drop_path(a, self.drop_path_rate, self.training)
        x = x + drop_path(self.mlp(self.norm2(x)), self.drop_path_rate, self.training)
        return x


class ConvStemPatchEmbedding(nn.Module):
    """224 -> 112 -> 56 -> 28 -> 14  => [B, 196, embed_dim]"""

    def __init__(self, in_channels=3, embed_dim=192):
        super().__init__()

        def cbr(i, o, s):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, s, 1, bias=False),
                nn.BatchNorm2d(o),
                nn.GELU(),
            )

        self.num_patches = 196
        self.stem = nn.Sequential(
            cbr(in_channels, 32, 2),
            cbr(32, 64, 2),
            cbr(64, 128, 2),
            nn.Conv2d(128, embed_dim, kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.stem(x).flatten(2).transpose(1, 2)


class CustomViTv2(CustomViT):
    def __init__(
        self,
        embed_dim=192,
        depth=6,
        num_heads=6,
        mlp_ratio=4,
        dropout=0.1,
        drop_path_rate=0.1,
        conv_stem=True,
    ):
        super().__init__(
            image_size=224,
            patch_size=16,
            in_channels=3,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        if conv_stem:
            self.patch_embed = ConvStemPatchEmbedding(embed_dim=embed_dim)

        rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            TransformerBlockDP(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path_rate=r,
            )
            for r in rates
        ])


class FlipTTA(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return 0.5 * (self.m(x) + self.m(torch.flip(x, dims=[3])))


# --------------------------------------------------------------------------------------
# END verbatim notebook model code
# --------------------------------------------------------------------------------------


class VisualAgent(Agent):
    """Agent 1: per-frame ViT scores on MTCNN face crops, aggregated to one video score."""

    name = "visual"
    MIN_FACE_FRAMES = 10   # pre-processed.ipynb treated <10 saved crops as incomplete

    def __init__(self, models_dir: Path | str | None = None, device: str | None = None,
                 batch_size: int = 16):
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model = None
        self.mtcnn = None
        self.threshold = 0.5
        self.aggregation = "mean_logit"
        self.metadata = {}
        self.variant = None

    # ------------------------------------------------------------------
    def _find_checkpoint(self):
        """Prefer the v2 checkpoint; fall back to the original v1 checkpoint."""
        for name in (CHECKPOINT_NAME, V1_CHECKPOINT_NAME):
            if (self.models_dir / name).is_file():
                return self.models_dir / name
        raise FileNotFoundError(
            f"No checkpoint in {self.models_dir} (expected {CHECKPOINT_NAME} or {V1_CHECKPOINT_NAME})"
        )

    def load(self) -> "VisualAgent":
        path = self._find_checkpoint()
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if "config" in ckpt:
            # v1 (notebook Cell 26): plain CustomViT, architecture stored in the checkpoint.
            # v1 was evaluated WITHOUT flip-TTA, with mean frame probability and threshold 0.5 (Cell 32/33).
            self.variant = "v1"
            net = CustomViT(**ckpt["config"])
            net.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.model = net.to(self.device).eval()
            default_aggregation, default_threshold = "mean", 0.5
        else:
            # v2 (notebook "Model V2" cell): EMA weights of CustomViTv2, evaluated with flip-TTA.
            self.variant = "v2"
            net = CustomViTv2()
            net.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.model = FlipTTA(net).to(self.device).eval()
            default_aggregation, default_threshold = "mean_logit", 0.5
        self.checkpoint_info = {"file": path.name, "variant": self.variant,
                                "epoch": ckpt.get("epoch"), "val_auc": ckpt.get("best_val_auc")}
        self.aggregation, self.threshold = default_aggregation, default_threshold

        meta_path = self.models_dir / METADATA_NAME
        if meta_path.is_file():
            with open(meta_path, encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.threshold = float(self.metadata.get("threshold", self.threshold))
            self.aggregation = self.metadata.get("aggregation", self.aggregation)
        elif self.variant == "v2":
            warnings.warn(
                f"{METADATA_NAME} not found: using aggregation='mean_logit', threshold=0.5. "
                "Not confirmed on validation data; export them from the notebook."
            )
        if self.aggregation not in ("mean_logit", "mean", "max", "top3", "top5", "top10"):
            raise ValueError(f"Unsupported aggregation: {self.aggregation}")

        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(image_size=FACE_IMAGE_SIZE, margin=FACE_MARGIN, keep_all=False,
                           select_largest=True, device=self.device)
        return self

    # ------------------------------------------------------------------
    def _extract_face_tensors(self, video_path: str):
        """Mirror pre-processed.ipynb extract_faces(); returns (tensors, frames_attempted)."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"OpenCV could not open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            raise ValueError("Video reports no frames")
        step = max(1, total // MAX_FRAMES)
        tensors, attempted, frame_idx = [], 0, 0
        with tempfile.TemporaryDirectory() as tmp:
            try:
                while cap.isOpened() and attempted < MAX_FRAMES:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_idx % step == 0:
                        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        crop_path = os.path.join(tmp, f"frame_{attempted:02d}.jpg")
                        try:
                            self.mtcnn(pil, save_path=crop_path)   # writes JPEG only if a face is found
                        except Exception:
                            pass
                        attempted += 1                              # notebook counts failures too
                        if os.path.isfile(crop_path):
                            img = Image.open(crop_path).convert("RGB")
                            tensors.append(eval_transform(img))
                    frame_idx += 1
            finally:
                cap.release()
        return tensors, attempted

    @torch.no_grad()
    def _frame_logits(self, tensors):
        out = []
        for i in range(0, len(tensors), self.batch_size):
            batch = torch.stack(tensors[i:i + self.batch_size]).to(self.device)
            out.append(self.model(batch).float().cpu())
        return torch.cat(out).numpy()

    def _aggregate(self, logits: np.ndarray) -> float:
        probs = 1.0 / (1.0 + np.exp(-logits))
        if self.aggregation == "mean_logit":
            return float(1.0 / (1.0 + np.exp(-logits.mean())))
        if self.aggregation == "mean":
            return float(probs.mean())
        if self.aggregation == "max":
            return float(probs.max())
        k = int(self.aggregation.replace("top", ""))
        return float(np.sort(probs)[::-1][:k].mean())

    # ------------------------------------------------------------------
    def _analyze(self, video_path, video_id=None, **context) -> dict:
        if self.model is None:
            self.load()
        tensors, attempted = self._extract_face_tensors(str(video_path))
        n_faces = len(tensors)
        face_ratio = n_faces / max(1, attempted)
        if n_faces < self.MIN_FACE_FRAMES:
            return {
                "status": "skipped",
                "error": f"Only {n_faces} face frames found (need >= {self.MIN_FACE_FRAMES})",
                "evidence": {"face_frames": n_faces, "frames_attempted": attempted},
            }
        logits = self._frame_logits(tensors)
        frame_probs = 1.0 / (1.0 + np.exp(-logits))
        prob = self._aggregate(logits)
        return {
            "fake_prob": prob,
            # confidence = how much of the sampled video had a usable face (not P(fake))
            "confidence": float(min(1.0, face_ratio)),
            "status": "ok",
            "evidence": {
                "binary_prediction": "FAKE" if prob >= self.threshold else "REAL",
                "decision_threshold": self.threshold,
                "aggregation": self.aggregation,
                "face_frames": n_faces,
                "frames_attempted": attempted,
                "frame_prob_mean": float(frame_probs.mean()),
                "frame_prob_std": float(frame_probs.std()),
                "frame_prob_max": float(frame_probs.max()),
                "fraction_frames_over_0.5": float((frame_probs >= 0.5).mean()),
                "checkpoint": self.checkpoint_info,
                "note": "Trained on FF++ C23 face crops; evidence, not proof.",
            },
        }


if __name__ == "__main__":
    import sys
    print(json.dumps(VisualAgent().load().analyze(sys.argv[1]), indent=2, allow_nan=False))