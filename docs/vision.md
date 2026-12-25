# Image input

The opt-in `--vision` flag accepts image and text content parts through the existing OpenAI-compatible chat API. CUDA serves images on supported Qwen3.5/3.8 dense checkpoints. Image features enter the existing model's prompt prefill; generated text still uses that family's normal decoder and speculative path.
The checkpoint must contain its vision tower, tokenizer, processor files and vision configuration; text-only conversions cannot recover image support from a flag.
This adapter takes no audio and generates no images. Qwen3.8 Flash Next supports images and
[video](#send-a-video) on one CUDA GPU with `--parallel` of at least two; see the
[Flash Next image recipe](recipes/flash-next-vision.md), including offline reconstruction of an EXL3 vision sidecar.
The eight-V100 Flash Next media profile (`--media-profile-manifest`) is described in
[the SM70 vision component](components/sm70-vision.md). Gemma 4 (image, video and, on E2B/E4B, audio input) and DeepSeek-V4.1
CUDA images use their own frontends; see their [recipes](recipes/README.md). Gemma 4 26B-A4B on eight V100s
(`--tp 8 --vision`, on the V100 production server since 2026-12-19) is described in the
[Gemma recipe](recipes/gemma-4.md#eight-v100s-tp8etp4).

## Start a server

Install the optional image dependencies in the Linux CUDA environment from the checkout you intend to serve:

```bash
python -m pip install '.[vision]'
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --vision
```

Supported Qwen vision towers use floating-point weights.

On a small CUDA card the resident tower and its 4 GiB workspace reserve take a large part of the startup budget. `--vision-offload` (with `--vision`, CUDA only) keeps the tower in host RAM, copies it to the GPU only while an image is encoded, and reserves 2.25 GiB instead. On one RTX 4090 with the Qwen3.8-27B EXL3 3.50bpw pack and DFlash2, the largest window with `--vision` went from 11,922 to 38,686 tokens; a 4,096-token image peaked about 1.3 GB above idle. Each image request pays the copy of the roughly 0.9 GiB tower to the GPU and back.
The tower shares the server process and the existing language model's embeddings; it does not load a second language model.
Dense Qwen CUDA two-rank mode encodes images on rank zero and sends their features and positions to rank one.
Use the model and drafter prerequisites from the [Qwen recipe](recipes/qwen3.8-27b.md).

## Send an image

Use OpenAI `image_url` content parts in user messages, interleaved with text in the intended order:

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path('photo.png').read_bytes()).decode()
body = {
    'model': 'Qwen3.8-27B-MLX-4bit',
    'messages': [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'Describe this image.'},
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + image,
                'detail': 'auto',
            }},
        ],
    }],
    'max_tokens': 128,
    'stream': False,
}
request = Request('http://127.0.0.1:8080/v1/chat/completions',
                  data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
with urlopen(request) as response:
    print(json.load(response)['choices'][0]['message']['content'])
```

`GET /v1/models` gives the exact model ID for the running server.
Tool results (`role: "tool"`) take `image_url` parts the same way, as agents send screenshots; the model's chat
template renders them inside the tool response.
Remote image URLs are off by default, so a server other machines can reach never fetches URLs on a client's behalf.
Start the server with `--vision-urls` to accept public HTTPS URLs on port 443 that serve `image/jpeg`, `image/png` or `image/webp`; plain HTTP, other ports, private, loopback, link-local and metadata addresses, file URLs and redirects to any of them are still refused.
Fetching a request's image URLs may take 10 s per image and 30 s in total; decoding is not timed (a time limit
refused growing conversations whenever the server's CPU was busy), it is bounded by the byte and pixel limits.
For a local image, send a data URL as above.
`stream: true` uses the usual text completion stream.
Image output is not generated.

## Send a video

Flash Next on CUDA (`--vision`, `--parallel` of at least two) also takes `video_url` parts in user messages, as
MP4, WebM, MOV or MKV data URLs (or public HTTPS URLs with `--vision-urls`); decoding needs PyAV (`pip install av`,
part of the `vision` extra on Linux):

```json
{"role": "user", "content": [
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}},
  {"type": "text", "text": "What happens in this clip?"}]}
```

Frames are sampled as Qwen3-VL's processor does: two a second spread over the whole video, at least 4 and at most
256, each pair of frames one block that the prompt prefixes with its time (`<1.5 seconds>`). Frames are sized so a
video takes at most 768 tokens a block and 16,384 in all (`TENSORFOLD_VIDEO_TOKENS`). The tower encodes a run of
blocks of at most 16,384 patches at a time, the scratch one full-size image needs, and blocks never attend to one
another. A request takes up to two videos of at most 64 MiB each and 96 MiB in all, and up to an hour of footage. The
CUDA server's generation request body is limited to 96 MiB, and a data URL's base64 counts against it, so inline
videos must stay well below those encoded-byte limits. Videos and images can share a message; the image limits count images
only.

## Limits and state

Dense Qwen accepts up to four JPEG, PNG or WebP images by default. The legacy Flash Next image/video
frontend defaults to 50 images. `--vision-max-images N` sets a positive image-count limit for supported
families served with `--vision`:

```bash
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --vision --vision-max-images 8
```

DeepSeek-V4.1 CUDA shares the context among image positions, text and the reply.
Remove `--vision-max-images` and `--vision-image-tokens` from DeepSeek-V4.1 CUDA launches.
Image preprocessing still applies the checkpoint's per-image geometry.
For DeepSeek-V4.1 CUDA, Pillow downsizes inputs above 16 Mi pixels or 8,192 pixels per side.
A request may carry 64 MiB of encoded images. Up to 1 GiB of prepared inline images is kept, so the images a
conversation sends again are not decoded again.
Source images may contain up to 64 Mi pixels to bound a single decode. The server decodes images
one at a time and retains the smaller of RGB input and packed vision patches. The history is bounded
by the shared context budget, and a request's decode work by 1 Gi source pixels across its history (checked from
each image's header before it is decoded; about 39 s of decoding at the worst measured rate, 8,192 x 8,192 lossless
WebP on the 8x V100 host's CPU, far less for photos).

The count includes **all images in the submitted message history**, including images from earlier turns
and tool results, in tool messages or sent as user image parts. Reading images one at a time can therefore
reach the limit. Once that history exceeds it, even a text-only follow-up is refused if the client resends
the images. Remove older image content from the submitted history, start a new conversation, or restart
the server with a larger count limit. The server does not discard images automatically.

Dense Qwen shares 4,096 visual tokens across the request's images by default. The legacy Flash Next frontend
shares 16,384 by default. On these Qwen CUDA paths, `--vision-image-tokens N` selects a shared budget of up to
65,536, and each image keeps at most 4,096. `detail: low` lowers an image's cap. Images smaller than an even
share leave the rest to larger ones, and the same image gets the same budget regardless of its position in the
request. The processor also applies the checkpoint's pixel range. The tower processes runs of up to 16,384
patches, including the case where a full-size image occupies a whole run. Expanded tokens count toward prompt
usage and the context window.

```bash
tensorfold serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --parallel 2 --vision \
  --vision-max-images 50 --vision-image-tokens 16384
```

Dense Qwen allows 10 MiB encoded per image and 20 MiB total. Legacy Flash Next allows 10 MiB per image and
64 MiB total. Both cap decoded images at 8,192 pixels per dimension and 16 Mi pixels per image. Their aggregate
pixel limits are 32 Mi and 128 Mi respectively. The CUDA request body cap is 96 MiB for chats and
`/v1/tokenize`, including data URL encoding. Image decoding applies EXIF orientation, composites transparency onto
white, and refuses animated or multipage inputs. Up to 16 requests prepare images at once. The server bounds the queue to 128 waiters and refuses
saturated or timed-out requests with HTTP 503. Optional [failure captures](api.md#context-and-errors) redact media
URLs and inline data.

Dense Qwen and legacy Flash Next prefill image requests from fresh state and keep text-only prefix reuse separate.
Reinclude image content parts needed for each turn. Qwen image requests carry their own multimodal rotary positions
and continuation offset. Media cache behavior for other profiles is described in their [model recipes](recipes/README.md),
including exact-image prefix reuse in recorded [DeepSeek-V4.1 runs](recipes/deepseek-v41-v100.md#image-input---vision).

## Verification

Compare image requests with `draft: true` and `draft: false` at identical sampling settings and seed, then compare concurrent requests with their solo results.
Tests cover input validation, bounded fetching, expanded prompt accounting, cache isolation, memory admission, rotary metadata and distributed transport contracts.
Each CUDA media profile needs its own hardware checks for image understanding, drafted/serial equality, concurrency,
chunked prefill, and memory before it qualifies for release.
Checkpoint metadata must describe the decoder separately from MTP: the `mlp_layer_types` list must match `num_hidden_layers` for Transformers validation. Preserve the separate MTP configuration and weights.
Image input stays experimental until the hardware matrix is complete, and makes no throughput claim.
