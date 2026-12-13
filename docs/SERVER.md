# The compute server

`crates/server` runs the app's depth and segmentation networks for a picture the page sends, on the CPU or on a graphics card, and answers with the depth map and the class map. The page does the rendering. First version: one user, one token, no encryption beyond https.

## What is built, what is not

Checked here (CPU only, no card in the sandbox): the token and origin rules, the start rules, the real networks over HTTP on the app's own engine and on ONNX Runtime's CPU provider, the network-file download script, the answer format.
The page has a client now (Development, Compute = Remote server; address and token fields, `crates/perception/src/remote.rs`), tested against the real server process on the CPU (`tools/test_remote.mjs`).
**NOT checked: any graphics card (CUDA, TensorRT, ROCm ...), the Docker image, the image workflow, a vast.ai rental, https through vast.ai's tunnel, a phone talking to the server (cross-origin, mixed content), the upload time on a mobile connection.**

## Settings (environment variables; the ones that matter have no default)

| variable | meaning |
|---|---|
| `FSD_TOKEN` | the one token, at least 32 characters (`openssl rand -hex 32`); the server does not start without it |
| `FSD_ORIGIN` | the page's origin, `https://biffjezos.github.io` (several: comma separated). Any other origin is refused, with or without the token |
| `FSD_BACKEND` | `own` (the app's own CPU engine) or `ort:<provider>[,<provider>...]` (ONNX Runtime) |
| `FSD_MODELS` | folder with the network files (`scripts/fetch-models.sh` fills it) |
| `ORT_DYLIB_PATH` | the ONNX Runtime library file, for `ort:` |
| `FSD_ADDR` | listen address, default `0.0.0.0:8080` |
| `FSD_PRELOAD` | networks to build at start, `outdoor-small-266,192x384`; a card that does not work stops the start here instead of at the first picture |
| `FSD_TUNNEL` | image only: `quick` starts a Cloudflare quick tunnel and prints its https address; stops the container when it cannot (see `scripts/start.sh`) |
| `FSD_CONCURRENCY` | pictures at once, default 1 |
| `FSD_TRAIN_DIR` | (optional) turns on training of the cleaning network on this machine; the folder where its weights (`cleaning-network.fsdclean`) are kept and read back at the next start. Without it the training routes answer 404 "training is not enabled" |
| `FSD_TRAIN_DEVICE` | `cuda`, `gpu` or `cpu`: where the cleaning-network steps run. `cuda` (the image's default) uses the same kernels written in CUDA C (`crates/cudatrain`, compiled by NVRTC at start; needs `libcuda.so.1` from the host driver and `libnvrtc.so.12`). `gpu` (the code's default when unset) uses the page's WGSL kernels (`crates/gputrain`) through Vulkan; there the instance needs `NVIDIA_DRIVER_CAPABILITIES=all` (the start script says if `libGLX_nvidia.so.0` is missing). A machine without the chosen card stops at start with the reason, it never trains on the CPU instead |
| `FSD_TRAIN_RING_MB` | memory for the training pairs, default 512 |
| `FSD_ORT_STRICT` | `1` = an operator the card does not have is an error, not ONNX Runtime's own CPU code |

No fallback anywhere: a backend or provider that cannot start stops the server (`ort:cuda` on a machine without CUDA exits with an error and never serves from the CPU); a missing network file is an error naming the file.

## Other cards

The `Backend` trait in `src/backend.rs` is all the HTTP part knows. `ort:` is one implementation that covers many cards by name, because ONNX Runtime has the providers: `cuda`, `tensorrt` (NVIDIA), `rocm`, `migraphx` (AMD), `openvino` (Intel), `directml` (any card on Windows), `coreml` (Apple), `cpu`. Which of them work depends on the ONNX Runtime library that is installed (its GPU build for that maker), so each provider is checked at start. A card without a provider in ONNX Runtime needs a new `Backend` (own kernels): one file and one line in `backend::open`.

## Wire

`POST /v1/infer?depth=outdoor-small-266&seg=192x384`, header `Authorization: Bearer <token>`, body = a JPEG (the page's camera picture, upright). The answer is `birdseye_core::wire`: depth as u16 in 1/256 m (the square side of the network), class map as u8 at a quarter of the segmentation input, and the milliseconds of each part. `GET /v1/info` (token) says what runs, `GET /health` answers `ok`. Networks are named like the page's: `<outdoor|indoor>-<small|base>-<196|266|518>` (Base 518 only), segmentation `<height>x<width>`, multiples of 32.

### The picture route the page uses: `POST /v1/frame`

Same header, same query (`?depth=<name>` and/or `?seg=<h>x<w>`), body = one `FSDP` picture per requested network, concatenated (`birdseye_core::fsdp`): the picture the network itself reads (depth: square of the network's size; segmentation: its height x width), already cut and resized by the page, so the server does no resizing and the two sides see the same pixels. Header `FSDP`, version 1, kind (0 depth, 1 segmentation), mode, width u16, height u16, length u32, then deflate of the MED (LOCO-I) prediction residuals. Mode 1 (Lossless: planes G, R-G, B-G) is what the page sends; mode 0 (YCbCr 4:2:0) is in the format, half the size, and costs more accuracy (see CLAUDE.md), the page does not use it. A wrong size, a missing or extra picture, a cut-off body or a stream that claims more than the size allows is a 400 that says which. Answer format v2: one deflate stream (depth deltas split into low and high bytes, then the class map), lossless, 35-51 % of the raw size on test pictures.
Sizes (lossless, test frames): about 220-240 KB for the 518 px depth picture and 220-260 KB for a 384x768 segmentation picture of a phone-like clip; a noisy sharp photo 580-680 KB each. The page sends one request per network pass.

## Run it here

    export FSD_TOKEN=$(openssl rand -hex 32) FSD_ORIGIN=https://biffjezos.github.io FSD_BACKEND=own FSD_MODELS=$PWD/models
    FSD_GRAPHS=../../web/models crates/server/scripts/fetch-models.sh outdoor-small segformer
    cd crates/server && cargo run --release

## On vast.ai (vast.ai's own docs, read through a web search; the whole chain is NOT tried yet)

1. **The image.** It is built by the workflow `Compute server image` (it runs on every push of `crates/server`, `crates/core`, `crates/nn` or the workflow itself on the working branch, or by hand) and published as `ghcr.io/biffjezos/fsd-server:latest`. A new package on ghcr is private: GitHub, your profile, Packages, `fsd-server`, Package settings, Change visibility, Public (the API cannot do this). The image does not run `docker` anywhere else, so the first build is the first test of the Dockerfile.
2. **The machine.** Vast.ai, Search: sort by price, any NVIDIA offer with at least 5 GB VRAM and "Max CUDA 12.x or more" (the image needs CUDA 12). Look at the offer's card name: Pascal cards (GTX 10xx, Quadro P) are the oldest ONNX Runtime's CUDA build may still support; if it does not, the server stops with that message at start and does NOT serve from the CPU. That is the point of the first test.
3. **The template** (Templates, New, or Edit image and config when you rent):
   - Image: `ghcr.io/biffjezos/fsd-server:latest`, launch mode **Docker ENTRYPOINT** (the image's own start script runs; the other two modes replace it with Vast's own start and the script would have to be copied into "On-start script").
   - Docker options: `-p 8080:8080 -e FSD_TOKEN=<64 random hex characters> -e FSD_ORIGIN=https://biffjezos.github.io -e FSD_TUNNEL=quick -e FSD_PRELOAD=outdoor-small-196,192x384`. Vast only passes `-e` and `-p` here. `openssl rand -hex 32` makes a token.
   - Disk: 20 GB is plenty (the networks are 100 MB and 15 MB).
4. **Rent, then open the instance's log.** The container prints `FSD ADDRESS: https://....trycloudflare.com` (the https address from a Cloudflare quick tunnel that the container itself starts, because Vast's Instance Portal only exists in Vast's own base images, not in ours) and later `backend ort:cuda` and `built ... in N s`. Any `START FAILED` line says why it stopped.
5. **Check on the phone:** open `<that address>/health`: it says `ok`. Then in the app: Development, Compute, Remote server, address = that https address, token = the token, press "Test the server". The address changes with every rental (quick tunnels are random); a stable address needs a named tunnel and a domain of your own.
6. **Destroy the instance** when done (stopping still bills the disk).
Pictures the server reads: JPEG, PNG, WebP (lossy and lossless) on `/v1/infer` (one picture of any size, the server resizes for each network), and the app's own `FSDP` pictures on `/v1/frame`. NOT accepted yet: AVIF (needs a native decoder) and H.264 video (needs a stream connection, not one request per picture).

## Training the cleaning network on the server (12 Dec 2026)

The page's Development, Cleaning network training, "Train on: Compute server" sends the training pairs here, the server trains the network and keeps it, and the page takes the new weights and uses them in the Render view. It is the same code as the local training (`birdseye_core::cleantrain`), so a network trained here is the file format the page loads. Address and token are the Compute settings' (Server address, Token); Compute itself can stay Auto or CPU, the depth and segmentation passes do not have to be remote.

Routes (all need the token; all answer 404 `training is not enabled on this server (FSD_TRAIN_DIR is not set)` without `FSD_TRAIN_DIR`):

| route | |
|---|---|
| `POST /v1/train/pairs` | body = one or more pairs in `birdseye_core::cleanwire` (`FSDT`: render RGBA, depth byte, truth RGB at 64..512 px, lossless, deflated MED residuals). A body that is cut or not pairs is 400 with the reason and nothing of it is kept. The answer is the status JSON. |
| `POST /v1/train/control?run=1` or `?run=0` | start or stop. Stopping writes the weights. Training needs 16 trainable pairs; with fewer the status note says how many. |
| `GET /v1/train/status` | JSON: `running`, `steps`, `pairs`, `trainable`, `held_out`, `ring_mb`, `received`, `loss`, `ms_step`, `report` (held-out score every 200 steps), `note`, `saved`, `dir` |
| `GET /v1/train/weights[?have=<steps>]` | the network file (`FSDCLN1`); with `have`, 204 when the server has nothing newer |
| `PUT /v1/train/weights` | replaces the server's network with a file (the page sends one when you "Load model file" in server mode); refused (400) while the training runs |

**What it is NOT:** with `FSD_TRAIN_DEVICE=cpu` the server trains on its CPU (all cores through rayon) and shares them with inference; the default `gpu` trains on the card. The GPU path is checked only by the browser self-test and a native build here (no Vulkan adapter in the sandbox): its first real run is on a rented card. The pairs are kept in memory only (after a restart the page sends them again; the weights survive in `FSD_TRAIN_DIR`). One network, one trainer: two pages sending pairs to the same server mix their pairs and train the same network. Weights written every 500 steps and on stop.

