"""ComfyUI nodes: save characters as RefMods and use them in MAGI-2 clips (needs Magi2-ComfyUI-HmAI)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from . import refmod as rf

CATEGORY = "HmAI/MAGI-2/RefMods"
SLOTS = 8
FULL, COMPRESSED = "Full Reference", "Compressed Reference"


def _pack(module="nodes"):
    """A module of the installed MAGI-2 pack. Its nodes are looked up when a node runs, so load order does not matter."""
    import nodes as comfy

    cls = comfy.NODE_CLASS_MAPPINGS.get("HmAIMagi2References")
    if cls is None:
        raise RuntimeError("Install the MAGI-2 nodes first: https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI")
    if module == "nodes":
        return sys.modules[cls.__module__]
    return importlib.import_module(f"{cls.__module__.rpartition('.')[0]}.{module}")


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2_refmods")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*map(Path, extra), Path(folder_paths.models_dir) / "magi2_refmods"]))


def _vae_choices():
    try:
        return _pack()._choices("vae")
    except Exception:  # the MAGI-2 pack is missing: keep the node visible, creating says what to install
        return (["Wan2.2_VAE.pth"],)


def _input_folder(folder):
    import folder_paths

    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / folder).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Use a folder inside ComfyUI's input folder.")
    if not path.is_dir():
        raise ValueError(f"There is no folder {folder!r} in ComfyUI's input folder.")
    return path


class HmAIMagi2RefModFolder:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_PICTURES", "INT")
    RETURN_NAMES = ("pictures", "count")
    FUNCTION = "load"
    DESCRIPTION = "Load every picture of a folder in ComfyUI's input folder, in alphabetical order."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder": ("STRING", {"default": "refmod_images", "tooltip": "A folder inside ComfyUI/input."}),
            "max_items": ("INT", {"default": 8, "min": 1, "max": 50}),
        }}

    @classmethod
    def IS_CHANGED(cls, folder, max_items=8):
        try:
            return "|".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in sorted(_input_folder(folder).iterdir()))
        except (OSError, ValueError):
            return ""

    def load(self, folder, max_items=8):
        images = rf.load_folder(_input_folder(folder), max_items)
        return images, len(images)


class HmAIMagi2RefModCreate:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_REFMODS", "STRING")
    RETURN_NAMES = ("refmods", "details")
    FUNCTION = "create"
    OUTPUT_NODE = True
    DESCRIPTION = "Turn a character's pictures into a RefMod file. No training: it needs only the Wan 2.2 VAE."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "name": ("STRING", {"default": "person_v1", "tooltip": "The same name and folder replaces the old file."}),
            "mode": ([FULL, COMPRESSED], {"tooltip": "Full keeps the most detail. Compressed shrinks the pictures first: "
                     "fewer tokens, faster clips."}),
            "compressed_size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 16,
                                "tooltip": "Longest side in pixels. Compressed mode only."}),
            "vae": _vae_choices(),
            "save": ("BOOLEAN", {"default": True}),
            "subfolder": ("STRING", {"default": "people", "tooltip": "Below models/magi2_refmods."}),
            "description": ("STRING", {"default": "", "multiline": True, "tooltip": "A note for you. Not sent to the model."}),
        }, "optional": {
            "images": ("IMAGE", {"tooltip": "Every picture of the batch is used."}),
            "image_2": ("IMAGE",), "image_3": ("IMAGE",), "image_4": ("IMAGE",),
            "pictures": ("HMAI_MAGI2_PICTURES", {"tooltip": "From Load RefMod Folder."}),
        }}

    def create(self, name, mode, compressed_size, vae, save, subfolder="", description="", images=None, image_2=None,
               image_3=None, image_4=None, pictures=None):
        import torch

        name = rf.clean_name(name)
        found = [a for batch in (images, image_2, image_3, image_4) if batch is not None for a in rf.to_uint8(batch)]
        found += pictures or []
        if not found:
            raise ValueError("Connect at least one picture.")
        pack, media, vae2, refs = _pack(), _pack("backend.media"), _pack("backend.vae2_2"), _pack("backend.references")
        if len(found) > refs.MAX_REFERENCE_IMAGES:
            raise ValueError(f"MAGI-2 takes at most {refs.MAX_REFERENCE_IMAGES} pictures, got {len(found)}.")
        size = compressed_size if mode == COMPRESSED else 0
        path = pack._path("vae", vae)
        device, interrupt = pack._prepare(4)
        encoder, latents = vae2.load_encoder(path, device), []
        try:
            with torch.inference_mode():
                for image in found:
                    interrupt()
                    frames = media._vae_frames_input(rf.shrink(refs.prepare_reference_image(image), size))
                    latents.append(encoder(frames[:, :, 0].to(device))[0].cpu().clone())
        finally:
            del encoder
        mod = rf.RefMod(name, tuple(found), tuple(latents), size, description)
        if save:
            mod = rf.save(mod, rf.output_path(_roots()[0], name, subfolder))
        details = f"{name}: {len(found)} picture(s), {mod.tokens} tokens" + (f"\n{mod.path}" if save else "\nnot saved")
        return {"ui": {"text": [details]}, "result": ([(mod, 1.0)], details)}


class HmAIMagi2RefModLoad:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_REFMODS", "STRING")
    RETURN_NAMES = ("refmods", "names")
    FUNCTION = "load"
    DESCRIPTION = "Load up to 8 saved RefMods, each with its own strength. Press R to refresh the list."

    @classmethod
    def INPUT_TYPES(cls):
        names, required = [rf.NONE, *rf.find(_roots())], {}
        for i in range(1, SLOTS + 1):
            required[f"refmod_{i}"] = (names,)
            required[f"strength_{i}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "1 = the pictures as they are. Lower values blur them, so the likeness fades. 0 leaves the character out."})
        return {"required": required, "optional": {"refmods": ("HMAI_MAGI2_REFMODS", {"tooltip": "Put these first."})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        files = rf.find(_roots())
        return "|".join(f"{n}:{files[n].stat().st_mtime_ns}" for n in map(str, kwargs.values()) if n in files)

    def load(self, refmods=None, **kwargs):
        files, out = rf.find(_roots()), list(refmods or [])
        for i in range(1, SLOTS + 1):
            name, strength = kwargs.get(f"refmod_{i}", rf.NONE), float(kwargs.get(f"strength_{i}", 1.0))
            if name == rf.NONE or strength <= 0:
                continue
            if name not in files:
                raise FileNotFoundError(f"RefMod {name!r} was not found in models/magi2_refmods.")
            out.append((rf.load(files[name]), min(1.0, strength)))
        return out, rf.names(out)


class HmAIMagi2RefModApply:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("HMAI_MAGI2_REFS", "STRING", "STRING")
    RETURN_NAMES = ("references", "labels", "prompt")
    FUNCTION = "apply"
    DESCRIPTION = ("Connect references to both Text Encode and Sampler. labels shows each character's names for the prompt. "
                   "In a connected prompt, <zara> becomes that character's figures.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "refmods": ("HMAI_MAGI2_REFMODS",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                         "tooltip": "Multiplied with each character's own strength."}),
        }, "optional": {"references": ("HMAI_MAGI2_REFS", {"tooltip": "Plain references. They are numbered first."}),
            "prompt": ("STRING", {"forceInput": True, "tooltip": "Write <zara> for the saved character zara. "
                       "Connect the prompt output to Text Encode."})}}

    def apply(self, refmods, strength=1.0, references=None, prompt=""):
        refs = _pack("backend.references")
        bundle, latents, key = references or (refs.ReferenceBundle(), refs.ReferenceLatents(audio_normalized=False), "")
        if strength > 0:
            groups, images = list(bundle.groups), list(latents.images)
            text = rf.labels(refmods, len(images) + 1)
            prompt, missing = rf.fill_names(prompt, refmods, len(images) + 1)
            unknown = rf.unknown_names(prompt)
            if unknown:
                raise ValueError(f"The prompt names {', '.join(unknown)}, but no loaded RefMod has that name. "
                                 f"Loaded: {', '.join('<' + m.name + '>' for m, _ in refmods)}.")
            if missing and prompt:
                text += "".join(f"\nWarning: the prompt does not use {name}. Write <{name}> in the prompt, "
                                f"or MAGI-2 will not know which pictures are {name}." for name in missing)
            for mod, own in refmods:
                groups += [refs.ReferenceGroup(kind="image", image=a) for a in mod.images]
                images += [rf.weaken(z, own * strength) for z in mod.latents]
                key += mod.key
            refs.check_limits(groups)
            bundle = refs.ReferenceBundle(tuple(groups))
            latents = refs.ReferenceLatents(list(latents.audios), images, list(latents.videos),
                                            list(latents.audio_parents), latents.audio_normalized)
            refs.validate_reference_latents(latents)
        else:
            text = "strength 0: no RefMods used"
        return {"ui": {"text": [text]}, "result": ((bundle, latents, key) if bundle else None, text, prompt)}


class HmAIMagi2RefModInspect:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("pictures", "details")
    FUNCTION = "inspect"
    OUTPUT_NODE = True
    DESCRIPTION = "Show what the RefMods hold."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"refmods": ("HMAI_MAGI2_REFMODS",)}}

    def inspect(self, refmods):
        import numpy as np
        import torch
        from PIL import Image

        if not refmods:
            raise ValueError("No RefMods are loaded.")
        lines, pictures = [], []
        for mod, strength in refmods:
            lines.append(f"{mod.name}: {len(mod.images)} picture(s), {mod.tokens} tokens, "
                         f"{f'compressed to {mod.size} px' if mod.size else 'full'}, strength {strength:g}"
                         + (f"\n  {mod.description}" if mod.description else ""))
            for a in mod.images:  # one batch needs one size
                canvas, image = Image.new("RGB", (768, 768)), Image.fromarray(a)
                image.thumbnail((768, 768))
                canvas.paste(image, ((768 - image.width) // 2, (768 - image.height) // 2))
                pictures.append(torch.from_numpy(np.asarray(canvas).copy()).float() / 255)
        text = "\n".join(lines)
        return {"ui": {"text": [text]}, "result": (torch.stack(pictures), text)}


_REGISTRY = [
    (HmAIMagi2RefModFolder, "Load MAGI-2 RefMod Folder"),
    (HmAIMagi2RefModCreate, "Create MAGI-2 RefMod"),
    (HmAIMagi2RefModLoad, "Load MAGI-2 RefMods"),
    (HmAIMagi2RefModApply, "Apply MAGI-2 RefMods"),
    (HmAIMagi2RefModInspect, "Inspect MAGI-2 RefMod"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
