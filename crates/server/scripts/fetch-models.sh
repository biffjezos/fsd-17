#!/bin/sh
# Puts the network files into $FSD_MODELS: the graph files from $FSD_GRAPHS (they are in this repository, web/models/) and the weights from
# their original source, each checked against its sha256 in models.txt. A file that is already there with the right sha256 is not fetched again.
#   fetch-models.sh outdoor-small indoor-small segformer   (the container's default: every size of both scenes except Base)
#   fetch-models.sh outdoor-small indoor-small outdoor-base indoor-base segformer
#   outdoor-large / indoor-large: 1.3 GB each (CC-BY-NC); the page can also ask a running server to fetch them (POST /v1/models/fetch)
# Any failure stops the script (and so the container): a wrong sha256 or a refused download is never skipped.
set -eu
: "${FSD_MODELS:?FSD_MODELS is not set: the folder for the network files}"
GRAPHS="${FSD_GRAPHS:-/opt/fsd/graphs}"
LIST="${FSD_MODEL_LIST:-$(dirname "$0")/../models.txt}"
mkdir -p "$FSD_MODELS"
[ "$#" -gt 0 ] || set -- outdoor-small segformer

for what in "$@"; do
  case "$what" in
    outdoor-small|indoor-small|outdoor-base|indoor-base|outdoor-large|indoor-large)
      scene="${what%-*}"; family="${what#*-}"
      file="depth_anything_v2_metric_${scene}_${family}.safetensors"
      # the graph files of this family: every size that exists in the repository
      for g in "$GRAPHS"/depth_${scene}_${family}_*.onnx; do
        [ -e "$g" ] || { echo "no graph files for $what in $GRAPHS" >&2; exit 1; }
        cp -f "$g" "$FSD_MODELS/"
      done ;;
    segformer) file="segformer_cityscapes_b0.onnx" ;;
    *) echo "unknown network '$what' (outdoor-small indoor-small outdoor-base indoor-base outdoor-large indoor-large segformer)" >&2; exit 1 ;;
  esac
  line="$(grep -P "^${file}\t" "$LIST" || true)"
  [ -n "$line" ] || { echo "$file is not in $LIST" >&2; exit 1; }
  sha="$(echo "$line" | cut -f2)"; url="$(echo "$line" | cut -f3)"
  if [ -f "$FSD_MODELS/$file" ] && [ "$(sha256sum "$FSD_MODELS/$file" | cut -d' ' -f1)" = "$sha" ]; then
    echo "$file: already there"; continue
  fi
  echo "$file: downloading from ${url%%/resolve*}"
  curl -fL --retry 3 --retry-delay 5 -o "$FSD_MODELS/$file.part" "$url"
  got="$(sha256sum "$FSD_MODELS/$file.part" | cut -d' ' -f1)"
  if [ "$got" != "$sha" ]; then
    rm -f "$FSD_MODELS/$file.part"
    echo "$file: sha256 is $got, expected $sha: the download is not the file this server was made for" >&2
    exit 1
  fi
  mv "$FSD_MODELS/$file.part" "$FSD_MODELS/$file"
done
echo "networks ready in $FSD_MODELS"
