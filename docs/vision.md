# Image and video input

`--vision` lets a server read images, and with some models video, in chat messages. The model answers with text. This page shows
how to start such a server, how to send an image or a video, and the limits. It applies in full to Qwen3.8-27B and Qwen3.8 Flash
Next on one or two newer GPUs; the other models have their own page for what differs:

| Model | Takes | Where |
| --- | --- | --- |
| Qwen3.5 and Qwen3.8 dense | Images | This page |
| Qwen3.8 Flash Next, one GPU, `--parallel` 2 or more | Images, [video](#send-a-video) | This page and the [Flash Next image recipe](recipes/flash-next-vision.md), with the image files for an EXL3 checkpoint |
| Flash Next on eight V100s | Images, video through the Responses API | [Media profile](components/sm70-vision.md) (`--media-profile-manifest`) |
| DeepSeek-V4.1 on eight V100s | Images | [Recipe](recipes/deepseek-v41-v100.md#image-input---vision) and [below](#deepseek-v41) |
| Gemma 4 26B-A4B, GB10 or eight V100s | Images, video | [Recipe](recipes/gemma-4.md) |
| Gemma 4 E2B and E4B | Images, video, audio | [E2B](recipes/gemma-4-e2b.md), [E4B](recipes/gemma-4-e4b.md) |
| GLM, Nemotron, Qwen3.6 | Text only | - |

## Start a server

```bash
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --vision
```

- The checkpoint must contain its image encoder (floating-point weights), tokenizer, processor files and vision configuration. A
  flag cannot add them to a text-only conversion.
- The containers for GB10 and one discrete GPU have the image libraries; V100s use the [media
  image](../deploy/v100/media-foundation.md). A source installation needs them: `python -m pip install '.[vision]'` in the
  checkout.
- The encoder runs in the server process and shares the language model's embeddings. It does not load a second language model. With
  `--tp 2`, rank 0 encodes the images and sends the result to rank 1.
- Drafting stays on.

**Small GPUs:** the encoder and its 4 GiB workspace reserve take a large part of the memory. `--vision-offload` keeps the encoder
in host memory, copies it to the GPU only while an image is encoded, and reserves 2.25 GiB instead. On one RTX 4090 with the
Qwen3.8-27B EXL3 3.50bpw pack and DFlash2, the largest window with `--vision` went from 11,922 to 38,686 tokens; a 4,096-token
image peaked about 1.3 GB above idle. Each image request pays the copy of the roughly 0.9 GiB tower to the GPU and back.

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

`GET /v1/models` gives the exact model ID for the running server. Tool results (`role: "tool"`) take `image_url` parts the same
way, as agents send screenshots; the model's chat template renders them inside the tool response. Remote image URLs are off by
default, so a server other machines can reach never fetches URLs on a client's behalf. Start the server with `--vision-urls` to
accept public HTTPS URLs on port 443 that serve `image/jpeg`, `image/png` or `image/webp`; plain HTTP, other ports, private,
loopback, link-local and metadata addresses, file URLs and redirects to any of them are still refused. Fetching a request's image
URLs may take 10 s per image and 30 s in total. Decoding has no time limit; the byte and pixel limits bound it. For a local image,
send a data URL as above. `stream: true` works as for text.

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
video takes at most 768 tokens a block and 16,384 in all (`PROVIDERONE_VIDEO_TOKENS`). The tower encodes a run of
blocks of at most 16,384 patches at a time, the scratch one full-size image needs, and blocks never attend to one
another. A request takes up to two videos of at most 64 MiB each and 96 MiB in all, and up to an hour of footage. The
CUDA server's generation request body is limited to 96 MiB, and a data URL's base64 counts against it, so inline
videos must stay well below those encoded-byte limits. Videos and images can share a message; the image limits count images
only.

## Limits and state

| Limit | Qwen dense | Flash Next, one GPU |
| --- | --- | --- |
| Images in a request (`--vision-max-images`) | 4 | 50 |
| Image tokens in a request (`--vision-image-tokens`, at most 65,536) | 4,096 | 16,384 |
| Image tokens of one image | 4,096 | 4,096 |
| Encoded size of one image, of all | 10 MiB, 20 MiB | 10 MiB, 64 MiB |
| Pixels of one image, of all | 16 Mi, 32 Mi | 16 Mi, 128 Mi |
| Longest side | 8,192 pixels | 8,192 pixels |
| Request body, base64 included | 96 MiB | 96 MiB |

```bash
providerone serve TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --parallel 2 --vision \
  --vision-max-images 50 --vision-image-tokens 16384
```

### All images of the chat count

The count includes **all images in the submitted message history**, including images from earlier turns
and tool results, in tool messages or sent as user image parts. Reading images one at a time can therefore
reach the limit. Once that history exceeds it, even a text-only follow-up is refused if the client resends
the images. Remove older image content from the submitted history, start a new conversation, or restart
the server with a larger count limit. The server does not discard images automatically.

### Size of an image

The images of a request share its image tokens. Images smaller than an even share leave the rest to larger ones, and the same
image gets the same budget at every position. `detail: low` lowers an image's share. The checkpoint's own pixel range applies too.
Image tokens count toward the prompt's usage and the context. The encoder processes at most 16,384 patches at a time.

JPEG, PNG and WebP are accepted, animated and multipage files are refused. EXIF orientation is applied and transparency is put on
white. Up to 16 requests prepare images at once and 128 wait; more, or a wait that is too long, gets HTTP 503.

### Cache

Qwen dense and Flash Next on newer GPUs compute a prompt with images from the start each time; only text prompts reuse kept state.
Send the images again with each turn that needs them. DeepSeek-V4.1 and Gemma 4 resume prompts with the same images
([recipes](recipes/README.md)). Saved [failure captures](api.md#context-and-errors) leave out media URLs and data.

### DeepSeek-V4.1

- Images, text and the reply share the context. There is no limit on the number of images; `--vision-max-images` and
  `--vision-image-tokens` are refused at startup.
- Images above 16 Mi pixels or 8,192 pixels a side are made smaller. A source image may have 64 Mi pixels, a request 64 MiB of
  encoded images.
- A request may decode 1 Gi source pixels over its whole history, checked from each image's header first. That takes about 39 s at
  the worst measured rate (8,192 x 8,192 lossless WebP on the CPU of the 8x V100 host), far less for photos.
- Up to 1 GiB of prepared inline images is kept, so images that a chat sends again are not decoded again.

## Check a new setup

Image input of the Qwen models is **experimental**: not every combination of checkpoint and GPU was tested, and no speed is
promised. Before you rely on one:

1. Send an image with `"draft": true` and `"draft": false`, with the same seed and sampling settings, and compare the replies.
2. Send several image requests together and compare them with the same requests alone.
3. Try a long prompt with an image, and watch the free GPU memory.

In a checkpoint that you converted yourself, the list `mlp_layer_types` must have `num_hidden_layers` entries, without the MTP
layers. Keep the MTP configuration and weights apart.
