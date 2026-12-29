"""RefMod files and settings for MAGI-2. No ComfyUI imports here, so it can be tested on its own."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

FORMAT = "magi2-refmod-1"
MAX_PICTURE = 2048  # longest side of the pictures kept in the file, for the text encoder
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
NONE = "(none)"


@dataclass(frozen=True)
class RefMod:
    name: str
    images: tuple  # [H, W, 3] uint8 each: the text encoder reads them for every clip
    latents: tuple  # [48, 1, h, w] each, Wan 2.2 VAE
    size: int = 0  # longest side given to the VAE; 0 = full
    description: str = ""
    path: str = field(default="", compare=False)

    @property
    def tokens(self):
        return sum(z.shape[1] * z.shape[2] * z.shape[3] for z in self.latents)

    @property
    def key(self):
        """Changes with the pictures only: a new strength keeps the clip's starting noise, so results can be compared."""
        digest = hashlib.sha256()
        for image in self.images:
            digest.update(image.tobytes())
        return digest.hexdigest()


def shrink(frames, size):
    """[1, H, W, 3] uint8 with its longest side at most `size`, in whole 16 px VAE cells. 0 = unchanged."""
    h, w = frames.shape[1:3]
    if not size or max(h, w) <= size:
        return frames
    k = size / max(h, w)
    fit = [max(16, round(x * k / 16) * 16) for x in (w, h)]
    return np.asarray(Image.fromarray(frames[0]).resize(fit, Image.Resampling.LANCZOS)).copy()[None]


def weaken(latent, strength):
    """Blend a latent with a blurred copy of itself. 1 = untouched, 0 = only the blur."""
    if strength >= 1:
        return latent
    z = latent.float()
    size = z.shape[1:]
    blur = torch.nn.functional.adaptive_avg_pool3d(z[None], (1, max(1, size[1] // 8), max(1, size[2] // 8)))
    blur = torch.nn.functional.interpolate(blur, size=size, mode="trilinear", align_corners=False)[0]
    return (strength * z + (1 - strength) * blur).to(latent.dtype)


def to_uint8(batch):
    """ComfyUI IMAGE [N, H, W, C] -> list of [H, W, 3] uint8, longest side at most MAX_PICTURE."""
    out = []
    for image in batch:
        a = (image[..., :3].detach().cpu().float().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        out.append(_limit(Image.fromarray(a)))
    return out


def _limit(image):
    if max(image.size) > MAX_PICTURE:
        image = image.copy()
        image.thumbnail((MAX_PICTURE, MAX_PICTURE), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGB")).copy()


def load_folder(folder, limit):
    files = sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES
                    and not p.name.startswith(".")), key=lambda p: p.name.casefold())[:limit]
    if not files:
        raise ValueError(f"No pictures in {folder}. Use png, jpg, webp or bmp files.")
    return [_limit(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for p in files]


def clean_name(name):
    name = re.sub(r"[^\w\- ]+", "_", str(name)).strip(" _")
    if not name:
        raise ValueError("Give the RefMod a name.")
    return name[:80]


def output_path(root, name, subfolder=""):
    parts = [clean_name(p) for p in re.split(r"[\\/]+", subfolder) if p.strip(" ._")]
    return Path(root, *parts, clean_name(name) + ".safetensors")


def save(mod, path):
    from safetensors.torch import save_file

    tensors = {}
    for i, (image, latent) in enumerate(zip(mod.images, mod.latents)):
        png = io.BytesIO()
        Image.fromarray(image).save(png, "PNG")
        tensors[f"image.{i}"] = torch.frombuffer(bytearray(png.getvalue()), dtype=torch.uint8)
        tensors[f"latent.{i}"] = latent.contiguous()
    meta = {"format": FORMAT, "name": mod.name, "count": str(len(mod.images)), "size": str(mod.size),
            "description": mod.description}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    save_file(tensors, str(part), metadata=meta)
    os.replace(part, path)
    return replace(mod, path=str(path))


def load(path):
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a MAGI-2 RefMod. MiniMax H3 RefMods hold latents of another "
                             "VAE: create the character again from its pictures.")
        count = int(meta["count"])
        images = tuple(np.asarray(Image.open(io.BytesIO(f.get_tensor(f"image.{i}").numpy().tobytes())).convert("RGB")).copy()
                       for i in range(count))
        latents = tuple(f.get_tensor(f"latent.{i}") for i in range(count))
    return RefMod(meta["name"], images, latents, int(meta["size"]), meta.get("description", ""), str(path))


def is_refmod(path):
    """Reads only the file's header."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            return n < 1 << 20 and json.loads(f.read(n)).get("__metadata__", {}).get("format") == FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def find(roots):
    """{"people/zara": path} for every MAGI-2 RefMod below the folders."""
    found = {}
    for root in map(Path, roots):
        if root.is_dir():
            for p in sorted(root.rglob("*.safetensors")):
                if is_refmod(p):
                    found.setdefault(p.relative_to(root).with_suffix("").as_posix(), p)
    return found


def names(refmods):
    """One line per RefMod for a person or a prompt writer: "<zara>: 2 pictures. The note saved with it"."""
    return "\n".join(f"<{m.name}>: {len(m.images)} picture{'s' if len(m.images) != 1 else ''}."
                     + (f" {' '.join(m.description.split())}" if m.description.strip() else "") for m, _ in refmods)


def fill_names(prompt, refmods, first=1):
    """Replace <name> with the RefMod's figures: "the woman from <zara>" -> "the woman from figure_1 and figure_2".
    Returns the prompt and the names it does not mention."""
    missing = []
    for mod, _ in refmods:
        figures = [f"figure_{first + i}" for i in range(len(mod.images))]
        first += len(figures)
        text = " and ".join(filter(None, [", ".join(figures[:-1]), figures[-1]]))
        prompt, hits = re.subn(rf"<\s*{re.escape(mod.name)}\s*>", text, prompt, flags=re.IGNORECASE)
        if not hits:
            missing.append(mod.name)
    return prompt, missing


def unknown_names(prompt):
    """Names in angle brackets that are still in the prompt after fill_names, such as <person_v1>."""
    return [m.group(0) for m in re.finditer(r"<[^<>\n]{1,64}>", prompt or "")]


def labels(refmods, first=1):
    """"zara = figure_1, figure_2" per RefMod. `first` is the number of its first picture."""
    lines = []
    for mod, _ in refmods:
        names = [f"figure_{first + i}" for i in range(len(mod.images))]
        first += len(names)
        lines.append(f"{mod.name} = {', '.join(names)}")
    return "\n".join(lines)
