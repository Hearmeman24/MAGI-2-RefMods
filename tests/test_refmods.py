"""Run: MAGI2_PACK=/path/to/Magi2-ComfyUI-HmAI pytest tests. No GPU and no weights needed."""
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get("MAGI2_PACK", HERE.parent / "Magi2-ComfyUI-HmAI"))


def load_package(name, path):
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ours(tmp_path, monkeypatch):
    folders = types.ModuleType("folder_paths")
    folders.models_dir = str(tmp_path / "models")
    folders.get_input_directory = lambda: str(tmp_path / "input")
    def missing(kind): raise KeyError(kind)
    folders.get_folder_paths = missing
    monkeypatch.setitem(sys.modules, "folder_paths", folders)
    pack = load_package("magi2_pack", PACK)
    comfy = types.ModuleType("nodes")
    comfy.NODE_CLASS_MAPPINGS = dict(pack.NODE_CLASS_MAPPINGS)
    monkeypatch.setitem(sys.modules, "nodes", comfy)
    monkeypatch.setattr(sys.modules["magi2_pack.nodes"], "_path", lambda kind, name: "vae")
    monkeypatch.setattr(sys.modules["magi2_pack.nodes"], "_prepare", lambda gib: ("cpu", lambda: None))
    import magi2_pack.backend.vae2_2 as vae

    def encoder(x):  # [1, 3, H, W] -> [1, 48, 1, h, w]
        z = torch.nn.functional.avg_pool2d(x, 16)
        return z.repeat(1, 16, 1, 1).unsqueeze(2)
    monkeypatch.setattr(vae, "load_encoder", lambda path, device: encoder)
    return load_package("magi2_refmods", HERE)


def picture(h, w, seed=0):
    return torch.rand(1, h, w, 3, generator=torch.Generator().manual_seed(seed))


def create(ours, name, **kw):
    args = dict(name=name, mode="Full Reference", compressed_size=512, vae="v", save=True, subfolder="people") | kw
    return ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModCreate"]().create(**args)["result"][0]


def test_saved_file_comes_back_the_same(ours):
    made = create(ours, "zara", images=picture(300, 200), image_2=picture(200, 300, 1))[0][0]
    node = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModLoad"]
    assert node.INPUT_TYPES()["required"]["refmod_1"][0] == ["(none)", "people/zara"]
    (back, strength), = node().load(refmod_1="people/zara", strength_1=0.7)[0]
    assert strength == 0.7 and back.name == "zara" and back.key == made.key
    assert all(np.array_equal(a, b) for a, b in zip(made.images, back.images))
    assert all(torch.equal(a, b) for a, b in zip(made.latents, back.latents))


def test_compressed_uses_fewer_tokens(ours):
    full, small = create(ours, "a", images=picture(900, 600)), create(ours, "b", images=picture(900, 600), mode="Compressed Reference")
    assert small[0][0].tokens < full[0][0].tokens / 2
    assert max(small[0][0].latents[0].shape[2:]) == 512 // 16
    assert small[0][0].images[0].shape == (900, 600, 3)  # the text encoder still gets the whole picture


def test_two_characters_after_plain_references(ours):
    import magi2_pack.backend.references as refs

    bundle = refs.append_image_references(picture(64, 64))
    plain = (bundle, refs.ReferenceLatents(images=[torch.zeros(48, 1, 4, 4)], audio_normalized=False), "k")
    mods = create(ours, "zara", images=picture(300, 200), image_2=picture(300, 200, 1)) + create(ours, "iris", images=picture(300, 200, 2))
    (out, latents, key), text, _ = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModApply"]().apply(mods, 1.0, plain)["result"]
    assert text == "zara = figure_2, figure_3\niris = figure_4"
    assert len(out) == len(latents.images) == 4 and key.startswith("k")
    assert torch.equal(latents.images[3], mods[1][0].latents[0])
    assert len(bundle) == len(plain[1].images) == 1  # the input is not changed


def test_strength_blurs_and_keeps_the_noise(ours):
    mods = create(ours, "zara", images=picture(300, 200))
    apply = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModApply"]().apply
    full, half = apply(mods, 1.0)["result"][0], apply([(mods[0][0], 0.5)], 1.0)["result"][0]
    master = apply(mods, 0.5)["result"][0]
    assert full[2] == half[2]
    assert half[1].images[0].std() < full[1].images[0].std()
    assert torch.equal(half[1].images[0], master[1].images[0])
    assert apply(mods, 0)["result"][0] is None


def test_folder_and_names(ours, tmp_path):
    folder = tmp_path / "input" / "refmod_images"
    folder.mkdir(parents=True)
    for n in ("b.png", "a.jpg"):
        Image.new("RGB", (32, 32)).save(folder / n)
    (folder / "notes.txt").write_text("x")
    node = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModFolder"]()
    assert node.load("refmod_images", 8)[1] == 2
    with pytest.raises(ValueError):
        node.load("../models", 8)
    create(ours, "../../evil", images=picture(64, 64), subfolder="../x")
    assert all((tmp_path / "models" / "magi2_refmods") in p.parents for p in tmp_path.rglob("*.safetensors"))


def test_h3_refmods_are_refused(ours, tmp_path):
    from safetensors.torch import save_file
    path = tmp_path / "models/magi2_refmods/h3.safetensors"
    path.parent.mkdir(parents=True)
    save_file({"latent": torch.zeros(1)}, str(path), metadata={"kind": "image"})
    rf = sys.modules["magi2_refmods.refmod"]
    assert rf.find([path.parent]) == {}
    with pytest.raises(ValueError, match="not a MAGI-2 RefMod"):
        rf.load(path)


def test_strength_matches_the_serverless_worker(ours):
    rf, z = sys.modules["magi2_refmods.refmod"], torch.randn(48, 1, 40, 30)
    blur = torch.nn.functional.adaptive_avg_pool3d(z[None], (1, 5, 3))
    blur = torch.nn.functional.interpolate(blur, size=(1, 40, 30), mode="trilinear", align_corners=False)[0]
    assert torch.allclose(rf.weaken(z, 0.3), 0.3 * z + 0.7 * blur)


def test_names_in_the_prompt_become_figures(ours):
    import magi2_pack.backend.references as refs

    plain = (refs.append_image_references(picture(64, 64)),
             refs.ReferenceLatents(images=[torch.zeros(48, 1, 4, 4)], audio_normalized=False), "k")
    mods = (create(ours, "zara", images=picture(64, 64), image_2=picture(64, 64, 1), description="Curly hair")
            + create(ours, "iris v2", images=picture(64, 64, 2)) + create(ours, "a.b", images=picture(64, 64, 3)))
    result = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModApply"]().apply(
        mods, 1.0, plain, "In figure_1, the woman from <Zara> meets <iris v2>. <zara> smiles.")["result"]
    assert result[2] == "In figure_1, the woman from figure_2 and figure_3 meets figure_4. figure_2 and figure_3 smiles."
    assert result[1].endswith("Warning: the prompt does not use a_b. Write <a_b> in the prompt, or MAGI-2 will not know which pictures are a_b.")
    _, names = ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModLoad"]().load(refmod_1="people/zara", refmod_2="people/iris v2")
    assert names == "<zara>: 2 pictures. Curly hair\n<iris v2>: 1 picture."


def test_unknown_name_stops_before_rendering(ours):
    mods = create(ours, "lana", images=picture(64, 64))
    with pytest.raises(ValueError, match="<person_v1>.*Loaded: <lana>"):
        ours.NODE_CLASS_MAPPINGS["HmAIMagi2RefModApply"]().apply(mods, 1.0, None, "The woman from <person_v1> waves.")
