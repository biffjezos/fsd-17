# Server settings

What to enter in the Vast template: [VAST.md](VAST.md).

**On Vast (the image) you set only `FSD_TOKEN` and `FSD_ORIGIN`** (plus `FSD_TUNNEL=quick` for an https address and `FSD_TRAIN_DIR` for training). Everything else has an image default, listed below.

Every setting is an environment variable. A value that is not allowed stops the start with a message that names the setting. Nothing falls back to another value.

## fsd-server

The column "you set it" says what you must set in the Vast template. "image sets it" means the image already has a value; set it only to change it. `fsd-server` itself refuses to start without those, which only matters when you run it outside the image.

| variable | in the Vast template | default | values |
|---|---|---|---|
| `FSD_TOKEN` | you set it | – | any string of at least 32 characters (`openssl rand -hex 32`) |
| `FSD_ORIGIN` | you set it | – | the page's origin, e.g. `https://biffjezos.github.io`; several separated by commas. Any other origin is refused, with or without the token |
| `FSD_BACKEND` | image sets it (`ort:cuda`) | – | what runs depth and segmentation: `own` (the app's CPU engine) or `ort:<provider>[,<provider>…]` (ONNX Runtime, needs `ORT_DYLIB_PATH`). Providers: `cuda`, `tensorrt` (NVIDIA), `rocm`, `migraphx` (AMD), `openvino` (Intel), `directml` (Windows), `coreml` (Apple), `cpu`. A list is an order inside one session. A provider that cannot start stops the server |
| `FSD_MODELS` | image sets it (`/models`) | – | folder with the network files |
| `ORT_DYLIB_PATH` | image sets it | – | path of the ONNX Runtime library (`libonnxruntime.so`; its GPU build for `cuda`) |
| `FSD_ORT_STRICT` | optional | off | `1`: an operator the provider lacks is an error instead of ONNX Runtime's own CPU code |
| `FSD_ADDR` | optional | `0.0.0.0:8080` | listen address `host:port` |
| `FSD_PRELOAD` | optional | none | networks built at start, comma separated: depth `<outdoor\|indoor>-<small\|base>-<size>` (size a multiple of 14; the graph file must exist: small 196, 266, 518; base 518), segmentation `<height>x<width>` (multiples of 32, 32–2048). A network that does not build stops the start. Networks not listed are built on their first request |
| `FSD_CONCURRENCY` | optional | `1` | pictures processed at once |
| `FSD_MAX_BODY` | optional | `8388608` | largest request body in bytes |
| `FSD_TRAIN_DIR` | optional | off | turns cleaning-network training on; the folder where its weights (`cleaning-network.fsdclean`) are kept and read back at the next start. Unset: the training routes answer 404 |
| `FSD_TRAIN_DEVICE` | image sets it (`cuda`) | `gpu` | where training steps run (only with `FSD_TRAIN_DIR`): `cuda` (CUDA C kernels through NVRTC; needs `libcuda.so.1` and `libnvrtc.so.12`), `gpu` (WGSL kernels through Vulkan; needs NVIDIA's Vulkan library), `cpu` (all cores). `cuda` and `gpu` on a machine without that card stop the start with the reason; they never train on the CPU instead |
| `FSD_TRAIN_RING_MB` | optional | `512` | memory for the training pairs, in MB |
| `FSD_BUILD` | optional | `unknown` | text shown in `/v1/info` (the image sets the commit) |

## Container image (`ghcr.io/biffjezos/fsd-server:<commit>`)

`scripts/start.sh` fetches the networks, optionally opens a tunnel, checks the card for training, then runs `fsd-server`. Defaults the image sets (override them in the template):

| variable | image default | values |
|---|---|---|
| `FSD_BACKEND` | `ort:cuda` | as above |
| `FSD_TRAIN_DEVICE` | `cuda` | `cuda`, `gpu`, `cpu` |
| `FSD_MODELS` | `/models` | folder |
| `FSD_ADDR` | `0.0.0.0:8080` | `host:port` |
| `ORT_DYLIB_PATH`, `LD_LIBRARY_PATH` | `/opt/onnxruntime/lib…` | the ONNX Runtime GPU build in the image |
| `NVIDIA_DRIVER_CAPABILITIES` | `compute,utility,graphics` | `all` is needed only for `FSD_TRAIN_DEVICE=gpu` on hosts that do not mount the Vulkan library |
| `FSD_FETCH` | `outdoor-small indoor-small segformer` | space separated: `outdoor-small`, `indoor-small`, `outdoor-base`, `indoor-base` (390 MB each), `segformer` |
| `FSD_TUNNEL` | unset | `quick`: starts a Cloudflare quick tunnel and prints `FSD ADDRESS: https://….trycloudflare.com`; the container stops if it cannot. Unset: no tunnel |
| `FSD_GRAPHS`, `FSD_MODEL_LIST`, `FSD_SCRIPTS` | `/opt/fsd/graphs`, `/opt/fsd/models.txt`, `/opt/fsd/scripts` | paths inside the image; no reason to change |

`FSD_TOKEN` and `FSD_ORIGIN` have no default and must be set in the template. Vast.ai splits variable values at spaces: put `FSD_FETCH` with several names in the on-start script (`export FSD_FETCH="outdoor-small segformer"`).

## Typical settings

| goal | settings |
|---|---|
| NVIDIA card, inference and training | image defaults, plus `FSD_TOKEN`, `FSD_ORIGIN`, `FSD_TUNNEL=quick`, `FSD_TRAIN_DIR=/train` |
| inference only | the same without `FSD_TRAIN_DIR` |
| training on the CPU on purpose | `FSD_TRAIN_DEVICE=cpu` |
| training through Vulkan | `FSD_TRAIN_DEVICE=gpu`, `NVIDIA_DRIVER_CAPABILITIES=all` |
| no GPU at all (test) | `FSD_BACKEND=own`, `FSD_TRAIN_DEVICE=cpu`, `FSD_MODELS=<folder>` |
