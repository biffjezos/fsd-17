#!/bin/sh
# Writes web/version.js with the current commit id (what the app shows). The Pages workflow does the same at deploy.
# There is no placeholder: without this file the app does not start.
set -e
cd "$(dirname "$0")/.."
printf "export const BUILD = '%s';\n" "$(git rev-parse --short=7 HEAD)" > web/version.js
