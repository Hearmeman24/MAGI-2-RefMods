# MAGI-2 RefMods for ComfyUI

> **Very experimental.** Expect bugs and changes that break saved files or workflows.

Save a character once, then use it in any [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) clip, with its own strength.

**RefMods were created by [Luisa (luisacaotica)](https://github.com/Luisacaotica)** in [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) for MiniMax H3. This is a separate set of nodes for MAGI-2, with new code that follows her design.

## Why RefMods

Without RefMods, you attach the same reference pictures to every workflow and every clip, and MAGI-2 encodes them again each time. A RefMod stores a character's pictures once, already encoded, in one file. After that you only pick the character by name:

- **No reattaching:** choose `zara` from a list instead of loading her pictures again.
- **The same character every time:** each clip gets exactly the same pictures and settings.
- **Several characters in one clip:** load up to 8 and write `<zara>` and `<iris>` in the prompt.
- **Easy to keep and share:** one file per character, in `models/magi2_refmods`.

## Runs on the fast MAGI-2 nodes

These nodes plug into **[Magi2-ComfyUI-HmAI](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI)**, our optimized MAGI-2 nodes for one GPU: INT4 weights, custom Triton kernels and a loader that streams the experts from RAM. They run MAGI-2 1.8 to 2.3 times as fast as the best other code we found (December 2026). On an RTX PRO 6000, a step at 848 x 480 and 12.5 fps takes 6.0 s instead of 13.7 s. Other cards and sizes are in [its README](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI#speed).

RefMods add reference tokens, so a step takes longer than in a clip without references.

## Nodes

| Node | What it does |
| --- | --- |
| Load MAGI-2 RefMod Folder | Loads every picture of a folder in `ComfyUI/input` |
| Create MAGI-2 RefMod | Saves pictures of one character as a RefMod, full or compressed |
| Load MAGI-2 RefMods | Loads up to 8 RefMods, each with a strength from 0 to 1 |
| Apply MAGI-2 RefMods | Connects them to Text Encode and Sampler, and shows the names for your prompt, such as `zara = figure_1, figure_2`. In a connected prompt, `<zara>` becomes those figures |
| Inspect MAGI-2 RefMod | Shows the saved pictures, tokens and settings |

A RefMod is not a LoRA: nothing is trained. Lower strength blurs the reference, so the likeness fades. Compressed RefMods use fewer tokens, so clips render faster.

## Install

Install [Magi2-ComfyUI-HmAI](https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI) and its models first. Then, from the `ComfyUI` folder:

```bash
git clone https://github.com/Hearmeman24/MAGI-2-RefMods custom_nodes/MAGI-2-RefMods
```

Restart ComfyUI and open the workflows in [`example_workflows`](example_workflows).

| Workflow | Use it to |
| --- | --- |
| MAGI-2 RefMod - Create | Save a character. Start here |
| MAGI-2 - RefMods - Custom Prompt | Make a clip with your saved characters. Write `the woman from <zara>` in the prompt, and her pictures are filled in |

RefMods are saved in `models/magi2_refmods`. The files contain the pictures themselves, so share them with care.

## Limits

- Pictures only. For video and sound, connect the MAGI-2 pack's References node to Apply.
- MiniMax H3 RefMod files do not load. Create the character again from its pictures.

## License

The code is [MIT](LICENSE). MAGI-2 and Magi2-ComfyUI-HmAI are for **non-commercial use only** (MAGI Model Community License).
