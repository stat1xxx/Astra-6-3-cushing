#!/usr/bin/env bash
# Strip container tags and encoder strings (x264 SEI, Lavf) without re-encoding the picture.
# Usage: ./clean_metadata.sh in.mp4 out.mp4
set -euo pipefail
ffmpeg -v error -y -i "$1" -map 0:v \
  -c:v copy -bsf:v filter_units=remove_types=6 \
  -map_metadata -1 -map_chapters -1 -fflags +bitexact -flags:v +bitexact \
  -movflags +faststart "$2"
