# Vast.ai template: what to enter

## Image

```
ghcr.io/biffjezos/fsd-server:8ec1302
```

Launch mode: **Docker ENTRYPOINT**.

The package must be public (GitHub, your profile, Packages, fsd-server, Package settings, Change visibility).

## Docker options

Replace `<TOKEN>` with 64 random hex characters (`openssl rand -hex 32`) and paste this line:

```
-p 8080:8080 -e FSD_TOKEN=<TOKEN> -e FSD_ORIGIN=https://biffjezos.github.io -e FSD_TUNNEL=quick -e FSD_TRAIN_DIR=/train
```

| option | what it does |
|---|---|
| `-p 8080:8080` | the server's port |
| `FSD_TOKEN` | the password the app sends. Keep it, you type the same one into the app |
| `FSD_ORIGIN` | the app's address; the server answers only this site |
| `FSD_TUNNEL=quick` | gives the server an https address, printed in the log |
| `FSD_TRAIN_DIR=/train` | turns on cleaning-network training. Leave it out for depth and segmentation only |

Nothing else goes in the template. Do not set `FSD_BACKEND`, `FSD_TRAIN_DEVICE`, `FSD_MODELS`, `FSD_FETCH`, `FSD_PRELOAD` or `NVIDIA_DRIVER_CAPABILITIES`: the image already has the right values (`ort:cuda`, `cuda`).

## Machine

An NVIDIA card with at least 5 GB VRAM and CUDA 12 or newer. Disk 20 GB.

## After you rent it

1. Open the instance log. It shows `FSD ADDRESS: https://….trycloudflare.com`. The address changes with every rental.
2. Open `<that address>/health`. It says `ok`.
3. In the app: Development, Compute = Remote server. Address = the FSD ADDRESS, token = your `FSD_TOKEN`. Press the test button.
4. For training: Development, Cleaning network training, "Where" = Compute server.
5. Destroy the instance when you are done.

## If the log says START FAILED

The line after it says what is missing. Send me the first 20 lines of the log.

Every other setting and its values: [SERVER_SETTINGS.md](SERVER_SETTINGS.md).
