#!/bin/sh
set -eu

root=$(CDPATH= cd "$(dirname "$0")" && pwd)
binary=$(mktemp "${TMPDIR:-/tmp}/inference-engine.XXXXXX")
trap 'rm -f "$binary"' EXIT
(cd "$root" && go build -o "$binary" ./app)
"$binary" "$@"
