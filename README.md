# MAGI-2 RefMods for ComfyUI

**Alpha.** Save a character once, then use it in any [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) clip, with its own strength.

**RefMods were created by [Luisa (luisacaotica)](https://github.com/Luisacaotica)** in [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) for MiniMax H3. This is a separate set of nodes for MAGI-2, with new code that follows her design.

## Nodes

| Node | What it does |
| --- | --- |
| Load MAGI-2 RefMod Folder | Loads every picture of a folder in `ComfyUI/input` |
| Create MAGI-2 RefMod | Saves pictures of one character as a RefMod, full or compressed |
| Load MAGI-2 RefMods | Loads up to 8 RefMods, each with a strength from 0 to 1 |
| Apply MAGI-2 RefMods | Connects them to Text Encode and Sampler, and shows the names for your prompt, such as `zara = figure_1, figure_2` |
| Inspect MAGI-2 RefMod | Shows the saved pictures, tokens and settings |

A RefMod is not a LoRA: nothing is trained. Lower strength blurs the reference, so the likeness fades. Compressed RefMods use fewer tokens, so clips render faster.

## Install

Install [Magi2-ComfyUI-HmAI](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI) and its models first. Then, from the `ComfyUI` folder:

```bash
git clone https://github.com/Hearmeman24/MAGI-2-RefMods custom_nodes/MAGI-2-RefMods
```

Restart ComfyUI and open the workflows in [`example_workflows`](example_workflows): **Create** first, then **Reference to video**.

RefMods are saved in `models/magi2_refmods`. The files contain the pictures themselves, so share them with care.

## Limits

- Pictures only. For video and sound, connect the MAGI-2 pack's References node to Apply.
- MiniMax H3 RefMod files do not load. Create the character again from its pictures.

## License

The code is [MIT](LICENSE). MAGI-2 and Magi2-ComfyUI-HmAI are for **non-commercial use only** (MAGI Model Community License).
