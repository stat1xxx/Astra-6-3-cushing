// Fetch real imagery of Cushing, Oklahoma from Microsoft Planetary Computer.
// Paste into the browser console on https://planetarycomputer.microsoft.com/api/stac/v1
// Downloads one archive: cushing_pack.tar with
//   s2_wide.jpg, s2_mid.jpg   - ESA Sentinel-2 L2A true colour (60 m and 10 m per px)
//   naip_NW/NE/SW/SE.jpg      - USDA NAIP aerial imagery, 0.6 m per px (from 0.3 m source)

const NAIP = [
  ['ok_m_3509603_sw_14_030_20230615_20230927', [-96.755, 35.871, -96.682, 35.941]],
  ['ok_m_3509603_nw_14_030_20230615_20230927', [-96.755, 35.934, -96.682, 36.004]],
  ['ok_m_3509602_se_14_030_20230615_20230927', [-96.818, 35.871, -96.745, 35.941]],
  ['ok_m_3509602_ne_14_030_20230615_20230927', [-96.818, 35.934, -96.745, 36.004]],
].map(([id, b]) => ({ col: 'naip', id, b, q: 'assets=image&asset_bidx=image%7C1%2C2%2C3' }));

const S2 = [
  ['S2C_MSIL2A_20250925T171101_R112_T14SPE_20250925T223314', [-97.9, 35.13, -96.67, 36.14]],
  ['S2C_MSIL2A_20250925T171101_R112_T14SPF_20250925T223314', [-97.89, 36.03, -96.64, 37.04]],
  ['S2B_MSIL2A_20250927T165959_R069_T14SQE_20250927T224244', [-96.6, 35.11, -95.56, 36.11]],
  ['S2C_MSIL2A_20250816T170911_R112_T14SQF_20250816T221914', [-96.78, 36.01, -95.52, 37.03]],
].map(([id, b]) => ({ col: 'sentinel-2-l2a', id, b, q: 'assets=visual' }));

// Render a lon/lat box R=[minLon,minLat,maxLon,maxLat] at `mpp` metres per pixel,
// stitching tiles of up to 2000 px from every item that overlaps it.
async function renderR(R, mpp, layers) {
  const k = Math.cos(35.94 * Math.PI / 180);
  const W = Math.round((R[2] - R[0]) * 111320 * k / mpp), H = Math.round((R[3] - R[1]) * 110950 / mpp);
  const c = new OffscreenCanvas(W, H), g = c.getContext('2d'), T = 2000;
  for (const ly of layers) {
    const b = [ly.b[0] + 0.002, ly.b[1] + 0.002, ly.b[2] - 0.002, ly.b[3] - 0.002];
    for (let ty = 0; ty < H; ty += T) for (let tx = 0; tx < W; tx += T) {
      const tw = Math.min(T, W - tx), th = Math.min(T, H - ty);
      const t = [R[0] + tx / W * (R[2] - R[0]), R[3] - (ty + th) / H * (R[3] - R[1]),
                 R[0] + (tx + tw) / W * (R[2] - R[0]), R[3] - ty / H * (R[3] - R[1])];
      const I = [Math.max(b[0], t[0]), Math.max(b[1], t[1]), Math.min(b[2], t[2]), Math.min(b[3], t[3])];
      if (I[0] >= I[2] || I[1] >= I[3]) continue;
      const x0 = (I[0] - R[0]) / (R[2] - R[0]) * W, x1 = (I[2] - R[0]) / (R[2] - R[0]) * W;
      const y0 = (R[3] - I[3]) / (R[3] - R[1]) * H, y1 = (R[3] - I[1]) / (R[3] - R[1]) * H;
      const w = Math.round(x1 - x0), h = Math.round(y1 - y0);
      if (w < 2 || h < 2) continue;
      const url = `/api/data/v1/item/bbox/${I.join(',')}/${w}x${h}.png?collection=${ly.col}&item=${ly.id}&${ly.q}&nodata=0`;
      const res = await fetch(url);
      if (!res.ok) continue;
      g.drawImage(await createImageBitmap(await res.blob()), x0, y0, x1 - x0, y1 - y0);
    }
  }
  return c.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
}

function tar(files) {
  const parts = [], enc = new TextEncoder();
  for (const [name, data] of files) {
    const h = new Uint8Array(512), put = (s, o) => h.set(enc.encode(s), o);
    put(name, 0); put('0000644\0', 100); put('0000000\0', 108); put('0000000\0', 116);
    put(data.byteLength.toString(8).padStart(11, '0') + '\0', 124);
    put(Math.floor(Date.now() / 1000).toString(8).padStart(11, '0') + '\0', 136);
    put('        ', 148); put('0', 156); put('ustar\0', 257); put('00', 263);
    let s = 0; for (const x of h) s += x;
    put(s.toString(8).padStart(6, '0') + '\0 ', 148);
    parts.push(h, new Uint8Array(data));
    const pad = (512 - data.byteLength % 512) % 512;
    if (pad) parts.push(new Uint8Array(pad));
  }
  parts.push(new Uint8Array(1024));
  return new Blob(parts);
}

(async () => {
  const files = [];
  const add = async (name, R, mpp, L) => files.push([name, await (await renderR(R, mpp, L)).arrayBuffer()]);
  const s2 = S2.slice().reverse(), naip = NAIP.slice().reverse();
  await add('s2_wide.jpg', [-97.40, 35.50, -96.10, 36.36], 60, s2);
  await add('s2_mid.jpg', [-96.95, 35.84, -96.58, 36.06], 10, s2);
  await add('naip_NW.jpg', [-96.80, 35.945, -96.7575, 35.975], 0.6, naip);
  await add('naip_NE.jpg', [-96.7575, 35.945, -96.715, 35.975], 0.6, naip);
  await add('naip_SW.jpg', [-96.80, 35.915, -96.7575, 35.945], 0.6, naip);
  await add('naip_SE.jpg', [-96.7575, 35.915, -96.715, 35.945], 0.6, naip);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(tar(files));
  a.download = 'cushing_pack.tar';
  document.body.appendChild(a); a.click();
  console.log('done', files.map(f => f[0]));
})();
