# The compute server

`crates/server` runs the app's depth and segmentation networks for a picture the page sends, on the CPU or on a graphics card, and answers with the depth map and the class map. The page does the rendering. First version: one user, one token, no encryption beyond https.

## What is built, what is not

Checked here (CPU only, no card in the sandbox): the token and origin rules, the start rules, the real networks over HTTP on the app's own engine and on ONNX Runtime's CPU provider, the network-file download script, the answer format.
The page has a client now (Development, Compute = Remote server; address and token fields, `crates/perception/src/remote.rs`), tested against the real server process on the CPU (`tools/test_remote.mjs`).
**NOT checked: any graphics card (CUDA, TensorRT, ROCm ...), the Docker image, the image workflow, a vast.ai rental, https through vast.ai's tunnel, a phone talking to the server (cross-origin, mixed content), the upload time on a mobile connection.**

## Settings

All of them, with their values and defaults: [SERVER_SETTINGS.md](SERVER_SETTINGS.md).

No fallback anywhere: a backend or provider that cannot start stops the server (`ort:cuda` on a machine without CUDA exits with an error and never serves from the CPU); a missing network file is an error naming the file.

## Other cards

The `Backend` trait in `src/backend.rs` is all the HTTP part knows. `ort:` is one implementation that covers many cards by name, because ONNX Runtime has the providers: `cuda`, `tensorrt` (NVIDIA), `rocm`, `migraphx` (AMD), `openvino` (Intel), `directml` (any card on Windows), `coreml` (Apple), `cpu`. Which of them work depends on the ONNX Runtime library that is installed (its GPU build for that maker), so each provider is checked at start. A card without a provider in ONNX Runtime needs a new `Backend` (own kernels): one file and one line in `backend::open`.

## Wire

`POST /v1/infer?depth=outdoor-small-266&seg=192x384`, header `Authorization: Bearer <token>`, body = a JPEG (the page's camera picture, upright). The answer is `birdseye_core::wire`: depth as u16 in 1/256 m (the square side of the network), class map as u8 at a quarter of the segmentation input, and the milliseconds of each part. `GET /v1/info` (token) says what runs, `GET /health` answers `ok`. Networks are named like the page's: `<outdoor|indoor>-<small|base>-<196|266|518>` (Base 518 only), `<outdoor|indoor>-large-518` (Large), `custom-<id>-<size>` (a network of your own, see below), segmentation `<height>x<width>`, multiples of 32.

### The picture route the page uses: `POST /v1/frame`

Same header, same query (`?depth=<name>` and/or `?seg=<h>x<w>`), body = one `FSDP` picture per requested network, concatenated (`birdseye_core::fsdp`): the picture the network itself reads (depth: square of the network's size; segmentation: its height x width), already cut and resized by the page, so the server does no resizing and the two sides see the same pixels. Header `FSDP`, version 1, kind (0 depth, 1 segmentation), mode, width u16, height u16, length u32, then deflate of the MED (LOCO-I) prediction residuals. Mode 1 (Lossless: planes G, R-G, B-G) is what the page sends; mode 0 (YCbCr 4:2:0) is in the format, half the size, and costs more accuracy (see CLAUDE.md), the page does not use it. A wrong size, a missing or extra picture, a cut-off body or a stream that claims more than the size allows is a 400 that says which. Answer format v2: one deflate stream (depth deltas split into low and high bytes, then the class map), lossless, 35-51 % of the raw size on test pictures.
Sizes (lossless, test frames): about 220-240 KB for the 518 px depth picture and 220-260 KB for a 384x768 segmentation picture of a phone-like clip; a noisy sharp photo 580-680 KB each. The page sends one request per network pass.

### The server's own networks: `/v1/models`

With Compute = Remote the browser loads NO network file: not the weights, not the graph. The page asks the server what it has and says so when it lacks one ("Server outdoor-large: missing. Fetch it in Development").
- `GET /v1/models` (token): JSON, one entry per network (`outdoor|indoor`-`small|base|large`, `segformer`) with `state` (`ready`, `missing`, `downloading`, `failed: <why>`), `bytes`, `have`, `sizes` (the input sizes its graph files cover), `licence`, and the list of `custom` networks. `ready` = the weights file has the size in `models.txt` and a graph file exists; it is a size check, the sha256 was checked when the file came.
- `POST /v1/models/fetch?id=outdoor-large` (token): the SERVER downloads the weights from their original source (Hugging Face, pinned revision, the `curl` of the image), checks the sha256 of `models.txt` and keeps the file only if it matches; the graph files come from the image (`FSD_GRAPHS`, `web/models`). A failure stays in the list as `failed: ...` until the next try. Large is 1.3 GB per scene (CC-BY-NC: not for commercial use) and is NOT in `FSD_FETCH all`.
- `PUT /v1/models/custom/<id>?sha256=<hex>` (token): body = an ONNX depth network, streamed to disk (no limit of the picture routes, at most 2 GB), kept only when its sha256 equals the one asked for. The contract: input NCHW `1x3xSxS`, ImageNet normalised; output the metric depth in metres (`1xSxS`); weights inside the file. Use it as `depth=custom-<id>-<S>` (the page: Development, Remote server, "Own depth network name"). Replacing a file makes the server build the network again from it.
Why a browser cannot take them: the page is 32-bit wasm (4 GB, 0.9 GB already used) and holds a file about three times while it loads, so `birdseye_core::fit` refuses a file above 1000 MB (less on a device that reports little memory) before any byte is requested, and the error says "Use Compute: Remote". Base (390 MB) still loads locally.

## Run it here

    export FSD_TOKEN=$(openssl rand -hex 32) FSD_ORIGIN=https://biffjezos.github.io FSD_BACKEND=own FSD_MODELS=$PWD/models
    FSD_GRAPHS=../../web/models crates/server/scripts/fetch-models.sh outdoor-small segformer
    cd crates/server && cargo run --release

## On vast.ai

What to enter in the template: [VAST.md](VAST.md).
