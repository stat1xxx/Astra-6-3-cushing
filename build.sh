#!/usr/bin/env bash
# Full build: stitch imagery, detect tanks, estimate fill, render video, add score, strip metadata.
# Usage: ./build.sh cushing_pack.tar
set -euo pipefail
tar xf "$1"
python3 -c "
import cv2,numpy as np
a=[cv2.imread(f'naip_{q}.jpg') for q in ['NW','NE','SW','SE']]
cv2.imwrite('naip_full.jpg',np.vstack([np.hstack(a[:2]),np.hstack(a[2:])]),[cv2.IMWRITE_JPEG_QUALITY,93])"
python3 prep.py      # colour-match Sentinel-2 to NAIP
python3 detect.py    # find bright roof discs        -> tanks_raw.json
python3 refine.py    # fit tank rims, measure shadow -> tanks.json
python3 fill.py      # filter, fill %, capacity      -> tanks_f.json
mkdir -p out
python3 render.py video 0 315 out/a.mp4 &
python3 render.py video 315 630 out/b.mp4 &
wait
printf "file 'a.mp4'\nfile 'b.mp4'\n" > out/l.txt
ffmpeg -v error -y -f concat -safe 0 -i out/l.txt -c copy render.mp4
python3 music.py     # original score -> music.wav
ffmpeg -v error -y -i render.mp4 -i music.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest mixed.mp4
./clean_metadata.sh mixed.mp4 astra_6_3_cushing.mp4
rm -rf out render.mp4 mixed.mp4
echo "done: astra_6_3_cushing.mp4"
