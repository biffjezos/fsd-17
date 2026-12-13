#!/bin/bash
# The container's start: download the networks (fetch-models.sh), optionally open an https address with a Cloudflare quick tunnel, run the server.
#   FSD_TUNNEL=quick   starts `cloudflared tunnel --url http://127.0.0.1:<port>` and prints the https address ("FSD ADDRESS: https://....trycloudflare.com").
#                      If cloudflared cannot make a tunnel within 90 s, or stops later, the container stops with that message: no plain-http start instead.
#   FSD_TUNNEL unset   no tunnel (the host's own https, or a plain port for a test from the same network).
# The server's own settings (FSD_TOKEN, FSD_ORIGIN, ...) have no defaults and the server refuses to start without them.
set -u
port="${FSD_ADDR:-0.0.0.0:8080}"; port="${port##*:}"
# FSD_FETCH: names separated by spaces or commas (Vast splits variable values at spaces); `all` = every network.
fetch="${FSD_FETCH:-outdoor-small indoor-small segformer}"
[ "$fetch" = all ] && fetch="outdoor-small indoor-small outdoor-base indoor-base segformer"
"${FSD_SCRIPTS:-/opt/fsd/scripts}/fetch-models.sh" $(echo "$fetch" | tr ',' ' ') || { echo "START FAILED: the networks could not be fetched" >&2; exit 1; }
tun=""
case "${FSD_TUNNEL:-}" in
  "") ;;
  quick)
    log=/tmp/cloudflared.log
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${port}" >"$log" 2>&1 &
    tun=$!
    url=""
    for _ in $(seq 1 90); do
      url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$log" | head -1)
      [ -n "$url" ] && break
      kill -0 "$tun" 2>/dev/null || { echo "START FAILED: cloudflared stopped:" >&2; tail -20 "$log" >&2; exit 1; }
      sleep 1
    done
    [ -n "$url" ] || { echo "START FAILED: no tunnel address after 90 s:" >&2; tail -20 "$log" >&2; kill "$tun" 2>/dev/null; exit 1; }
    echo "FSD ADDRESS: $url   (type this into the app: Development, Compute, Remote server; the origin the server accepts is FSD_ORIGIN)"
    ;;
  *) echo "START FAILED: FSD_TUNNEL is empty or 'quick', not '${FSD_TUNNEL}'" >&2; exit 1 ;;
esac
# Training on a card: `cuda` (the image's default) needs the driver's libcuda.so.1 and NVRTC; `gpu` needs Vulkan, which the NVIDIA runtime
# mounts only with the "graphics" capability (libGLX_nvidia.so.0). Say what this container got, and stop with the remedy when it is
# missing; nothing trains on the CPU instead (FSD_TRAIN_DEVICE=cpu is the user's choice).
dev="${FSD_TRAIN_DEVICE:-gpu}"
if [ -n "${FSD_TRAIN_DIR:-}" ] && [ "$dev" != cpu ]; then
  echo "card check: NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}; $(nvidia-smi -L 2>&1 | head -1)"
  if [ "$dev" = cuda ]; then
    for lib in libcuda.so.1 libnvrtc.so.12; do
      ldconfig -p | grep -q "$lib" || { echo "START FAILED: FSD_TRAIN_DEVICE=cuda: $lib is missing in this container. libcuda comes from the host driver (start the container with NVIDIA_DRIVER_CAPABILITIES=compute,utility or all); libnvrtc is in the image. Create a NEW instance, or set FSD_TRAIN_DEVICE=cpu to train on the CPU on purpose." >&2; exit 1; }
    done
  elif [ "$dev" = gpu ] && ! ldconfig -p | grep -q 'libGLX_nvidia.so.0'; then
    echo "START FAILED: this container has no NVIDIA Vulkan library (libGLX_nvidia.so.0), so the card cannot train through Vulkan. The host mounts it only when the container is started with NVIDIA_DRIVER_CAPABILITIES=all (or compute,utility,graphics). Set that variable in the template's environment and create a NEW instance, set FSD_TRAIN_DEVICE=cuda, or set FSD_TRAIN_DEVICE=cpu to train on the CPU on purpose." >&2
    exit 1
  fi
fi
fsd-server &
srv=$!
# whichever of the two ends first ends the container, with its code
wait -n ${tun:+"$tun"} "$srv"
code=$?
echo "STOPPED: $( [ -n "$tun" ] && ! kill -0 "$tun" 2>/dev/null && echo 'the tunnel ended' || echo 'the server ended') (code $code)" >&2
kill "$srv" ${tun:+"$tun"} 2>/dev/null
exit $((code == 0 ? 1 : code))
