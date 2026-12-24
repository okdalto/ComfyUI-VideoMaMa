# ComfyUI-VideoMaMa

ComfyUI nodes for VideoMaMa: mask-guided video matting, with a SAM2 node and a point selector for making the input mask.

[Paper](https://arxiv.org/abs/2601.14255) · [Original code](https://github.com/cvlab-kaist/VideoMaMa) · [Weights](https://huggingface.co/SammyLim/VideoMaMa) · [Comfy Registry](https://registry.comfy.org/nodes/ComfyUI-VideoMaMa)

![VideoMaMa workflow](assets/workflow.png)

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/okdalto/ComfyUI-VideoMaMa.git
cd ComfyUI-VideoMaMa
pip install -r requirements.txt
```

Restart ComfyUI. The nodes are in the **VideoMaMa** category. You need Python 3.10+, PyTorch 2.0+ and a CUDA GPU.

### SAM2 (optional)

Only the SAM2 Video Mask Generator node needs SAM2. You can also feed masks from any other node and skip this step.

Install it with the same Python that runs ComfyUI, in a folder outside ComfyUI, then restart ComfyUI:

```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
```

A clone placed directly in the ComfyUI folder hides the installed package. SAM2 itself asks for PyTorch 2.5.1 or newer. Up to version 1.0.2 this node cloned and installed SAM2 by itself when ComfyUI started. It no longer does; a copy it already made in `ComfyUI-VideoMaMa/sam2` is still used.

## Models

Missing models are downloaded from Hugging Face the first time a node needs them, into `ComfyUI/models/VideoMaMa/`:

| Model | Folder | Download |
|---|---|---|
| [Stable Video Diffusion XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) (base) | `stabilityai/stable-video-diffusion-img2vid-xt/` | 32.6 GB |
| [VideoMaMa](https://huggingface.co/SammyLim/VideoMaMa) (UNet) | `VideoMaMa/` | 6.1 GB |
| [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) (optional) | `sam2/` | 0.9 GB (large) |

The automatic download takes the whole Stable Video Diffusion repository, but only five files of it are used (about 1.5 GB). To save the space, download those yourself before the first run:

```bash
cd ComfyUI/models
hf download stabilityai/stable-video-diffusion-img2vid-xt \
    feature_extractor/preprocessor_config.json \
    image_encoder/config.json image_encoder/model.fp16.safetensors \
    vae/config.json vae/diffusion_pytorch_model.fp16.safetensors \
    --local-dir VideoMaMa/stabilityai/stable-video-diffusion-img2vid-xt
```

The path fields in the nodes are relative to `ComfyUI/models/VideoMaMa/`, and a leading `checkpoints/` is ignored. Versions up to 1.0.2 kept the models in `custom_nodes/ComfyUI-VideoMaMa/checkpoints/`; anything already there is still found and used first. An absolute path to an existing folder also works.

## Nodes

### VideoMaMa Pipeline Loader

Loads the Stable Video Diffusion image encoder and VAE together with the VideoMaMa UNet.

| Input | Type | Default | |
|---|---|---|---|
| `base_model_path` | STRING | `checkpoints/stabilityai/stable-video-diffusion-img2vid-xt` | Stable Video Diffusion folder |
| `unet_checkpoint_path` | STRING | `checkpoints/VideoMaMa` | VideoMaMa folder |
| `precision` | `fp16`, `bf16` | `fp16` | |
| `enable_model_cpu_offload` | BOOLEAN | on | Keeps each model on the CPU until its step |
| `vae_encode_chunk_size` | INT, 1–25 | 4 | Frames the VAE encodes and decodes at once. Lower uses less VRAM and is slower |
| `attention_mode` | `auto`, `xformers`, `sdpa`, `none` | `auto` | `auto` tries xformers, then PyTorch SDPA |
| `enable_vae_tiling` | BOOLEAN | off | |
| `enable_vae_slicing` | BOOLEAN | on | |

Output: `VIDEOMAMA_PIPELINE`.

### VideoMaMa Sampler

Turns a rough mask into a matte for every frame.

| Input | Type | Default | |
|---|---|---|---|
| `pipeline` | VIDEOMAMA_PIPELINE | | |
| `images` | IMAGE | | Video frames |
| `masks` | MASK | | One mask per frame |
| `seed` | INT | 42 | |
| `max_resolution` | INT, 256–2048 | 1024 | Longest side while processing. The aspect ratio is kept and both sides are rounded down to a multiple of 8, so 1920x1080 runs at 1024x576 |
| `fps` | INT, 1–60 | 7 | Stable Video Diffusion conditioning value |
| `motion_bucket_id` | INT, 1–255 | 127 | Stable Video Diffusion conditioning value |
| `noise_aug_strength` | FLOAT, 0–1 | 0.0 | Stable Video Diffusion conditioning value |

Output: `MASK`, resized back to the input resolution.

### SAM2 Video Mask Generator

Tracks an object through the video from points placed on the first frame.

| Input | Type | Default | |
|---|---|---|---|
| `images` | IMAGE | | Video frames |
| `checkpoint_path` | STRING | `checkpoints/sam2/sam2.1_hiera_large.pt` | |
| `config_name` | STRING | `configs/sam2.1/sam2.1_hiera_l.yaml` | Picks the model size: `_l`, `_b+`, `_s` or `_t`. Change `checkpoint_path` to match |

Output: `MASK`.

Click **Select Points** on the node to place the points:

![SAM2 point selector](assets/points.png)

- Left click adds a point on the object (green), right click adds a point on the background (red).
- Middle click or Ctrl+click removes the nearest point.
- `+` and `-` switch what a left click adds.
- **Save** keeps the points, **Cancel** or Esc drops the changes, **Clear All** removes every point.

The selector shows the first frame of a video from the ComfyUI `input` folder. Copy a video stored anywhere else into `input` first, otherwise the points have to be placed on an empty grid.

## Example workflow

[`examples/VideoMaMa_simple_example.json`](examples/VideoMaMa_simple_example.json): load a video, make masks with SAM2, run VideoMaMa, save both as video. Drag it into ComfyUI and pick your own video in the Load Video node; the clip it was saved with is not in this repository. It uses only these nodes and ComfyUI's own.

## Known issues

- All frames go through the UNet in one pass, so VRAM grows with both `max_resolution` and the number of frames. There is no windowed mode yet ([#4](https://github.com/okdalto/ComfyUI-VideoMaMa/issues/4)).
- In [#3](https://github.com/okdalto/ComfyUI-VideoMaMa/issues/3) a user ran out of memory at 1280 on a 24 GB card. Another works around it by feeding small batches, and a third reports flicker between batches.
- The number of masks must equal the number of images, otherwise the sampler stops with an error.

## Credits and citation

All model work is by the VideoMaMa authors; this repository wraps it for ComfyUI. They have since released [VideoMaMa++](https://github.com/cvlab-kaist/VideoMaMa-PlusPlus), which these nodes do not cover.

Handling of masks from other nodes, the attention and VAE memory options and the bf16 fix were contributed by [roverdude24](https://github.com/okdalto/ComfyUI-VideoMaMa/pull/2).

```bibtex
@article{lim2026videomama,
  title={VideoMaMa: Mask-Guided Video Matting via Generative Prior},
  author={Lim, Sangbeom and Oh, Seoung Wug and Huang, Jiahui and Yoon, Heeji and Kim, Seungryong and Lee, Joon-Young},
  journal={arXiv preprint arXiv:2601.14255},
  year={2026}
}
```

## License

| Part | License |
|---|---|
| Code in this repository | [CC BY-NC 4.0](LICENSE), non-commercial use only, as in the original VideoMaMa code |
| VideoMaMa weights | [Stability AI Community License](https://huggingface.co/SammyLim/VideoMaMa) |
| Stable Video Diffusion XT weights | [Stability AI Community License](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md) |
| SAM2 code and checkpoints | [Apache-2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE) |

`pipeline_svd_mask.py` comes from [cvlab-kaist/VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa) and was changed for ComfyUI (CPU offload, chunked VAE, attention options, progress bar). Its pipeline classes follow the Stable Video Diffusion pipeline of [Hugging Face diffusers](https://github.com/huggingface/diffusers) (Apache-2.0).

## More ComfyUI nodes

[PersonaLive](https://github.com/okdalto/ComfyUI-PersonaLive) · [FlashPortrait](https://github.com/okdalto/ComfyUI-FlashPortrait) · [WithAnyone](https://github.com/okdalto/ComfyUI-WithAnyone) · **VideoMaMa** · [Video-As-Prompt](https://github.com/okdalto/ComfyUI-Video-As-Prompt) · [Color-Matcher](https://github.com/okdalto/ComfyUI-Color-Matcher) · [NTSC](https://github.com/okdalto/comfy_ntsc_node)
