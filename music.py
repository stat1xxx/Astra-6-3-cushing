"""Original cinematic score for the ASTRA 6.3 Cushing clip (21 s, 120 BPM, D minor).
Hybrid-orchestral palette, all synthesized: string-ensemble ostinato, low brass braams,
felt-piano motif, ticking clock, taiko-style hits, sub drops, convolution reverb,
kick sidechain and a bus glue/limiter. Cues follow render.py."""
import numpy as np, wave
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
DUR = 21.0
N = int(SR * DUR)
BEAT = 0.5
rng = np.random.default_rng(23)
T_SCAN, T_SCAN_END = 3.4, 5.9
T_DIVE, T_LOCK, T_SUN, T_MEASURE, T_FILL = 6.9, 8.2, 8.7, 9.5, 10.2
T_OUT, T_HUB = 11.6, 13.0
T_CARD, T_EIA_CARD, T_DELTA, T_PRINT, T_END = 16.6, 17.6, 18.3, 19.8, 20.0

def bus(): return np.zeros((N, 2))
DRY, VERB, DUCK = bus(), bus(), bus()   # DUCK: sidechained by the kick, also sent to reverb
KICKS = []

def put(b, sig, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= N or i < 0: return
    sig = np.asarray(sig)
    if sig.ndim == 1:
        l = np.cos((pan + 1) * np.pi / 4) * 1.414; r = np.sin((pan + 1) * np.pi / 4) * 1.414
        sig = np.stack([sig * l, sig * r], 1)
    sig = sig[:N - i] * gain
    b[i:i + len(sig)] += sig

def lp(x, f, o=2): return sosfilt(butter(o, min(f, 20000), 'low', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x, axis=0)
def nf(m): return 440 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n) / SR
def adsr(n, a, d, s, r):
    t = tt(n); dur = n / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    return e * np.clip((dur - t) / max(r, 1e-4), 0, 1)

def saw(f, n, ph=None, vib=0.0, vr=5.0):
    t = tt(n); ph = rng.uniform() if ph is None else ph
    fm = f * (1 + vib * np.sin(2 * np.pi * vr * t + rng.uniform(0, 6)))
    p = (np.cumsum(fm) / SR + ph) % 1.0
    return 2 * p - 1

def ensemble(m, n, voices=7, spread=0.012, vib=0.0025):
    """Stereo section: detuned voices, random phases, slow drift, spread across the field."""
    out = np.zeros((n, 2))
    for k in range(voices):
        d = spread * (k / (voices - 1) - 0.5) if voices > 1 else 0
        v = saw(nf(m) * (1 + d), n, vib=vib, vr=rng.uniform(4.5, 6.0))
        pan = -0.8 + 1.6 * k / max(voices - 1, 1)
        out[:, 0] += v * np.cos((pan + 1) * np.pi / 4); out[:, 1] += v * np.sin((pan + 1) * np.pi / 4)
    return out / voices

def strings_pad(chord, dur, att=1.2, cut=1800):
    n = int(dur * SR)
    x = sum(ensemble(m, n, 6, 0.01) for m in chord) / len(chord)
    x = lp(hp(x, 120), cut, 2)
    return x * adsr(n, att, 1.0, 0.85, 0.8)[:, None]

def ostinato_note(m, dur, cut0=2600):
    """Short bowed spiccato: ensemble saw through a decaying low-pass."""
    n = int(dur * SR)
    x = ensemble(m, n, 5, 0.008, 0.0) + 0.5 * ensemble(m + 12, n, 3, 0.006, 0.0)
    e = adsr(n, 0.008, 0.07, 0.25, 0.05)
    x = lp(x, cut0, 2) * e[:, None]
    return hp(x, 90)

def braam(chord, dur, open_t=0.6):
    """Low brass: thick saws, opening filter, a little drive."""
    n = int(dur * SR); t = tt(n)
    x = sum(ensemble(m, n, 5, 0.006, 0.0015) for m in chord) / len(chord)
    out = np.zeros_like(x); blk = 1024
    for i in range(0, n, blk):
        k = min(1, t[i] / open_t)
        fc = 180 + 1400 * k * np.exp(-max(0, t[i] - open_t) / 1.2)
        out[i:i + blk] = lp(x[i:i + blk], fc, 1)
    out = np.tanh(out * 2.2) / 2.2
    sub = np.sin(2 * np.pi * nf(chord[0] - 12) * t)[:, None] * 0.5
    return (out + sub) * adsr(n, 0.05, 1.4, 0.4, 0.6)[:, None]

def piano(m, dur=2.5, vel=1.0):
    """Felt piano: inharmonic partials with per-partial decay plus a soft hammer."""
    n = int(dur * SR); t = tt(n); f = nf(m); B = 0.0004
    x = np.zeros(n)
    for h in range(1, 12):
        fh = f * h * np.sqrt(1 + B * h * h)
        if fh > 12000: break
        x += np.sin(2 * np.pi * fh * t + rng.uniform(0, 6)) * np.exp(-t * (0.9 + 0.55 * h)) / h ** 1.3
    hammer = lp(rng.standard_normal(n), 1800) * np.exp(-t / 0.012) * 0.15
    x = (x + hammer) * np.minimum(1, t / 0.004)
    x = lp(x, 2200 + 2500 * vel)
    return x * vel

def tick(hi=True):
    n = int(0.05 * SR); t = tt(n)
    x = bp(rng.standard_normal(n), 1800, 5200) * np.exp(-t / 0.006)
    x += np.sin(2 * np.pi * (1650 if hi else 1250) * t) * np.exp(-t / 0.01) * 0.6
    return x

def taiko(dur=2.0, pitch=58):
    n = int(dur * SR); t = tt(n)
    f = pitch * (1 + 0.6 * np.exp(-t / 0.03))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.45)
    skin = lp(rng.standard_normal(n), 900) * np.exp(-t / 0.06) * 0.5
    slap = bp(rng.standard_normal(n), 1500, 5000) * np.exp(-t / 0.008) * 0.25
    return np.tanh((body + skin + slap) * 1.5)

def kick():
    n = int(0.5 * SR); t = tt(n)
    f = 46 + 90 * np.exp(-t / 0.03)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.3)
    x += bp(rng.standard_normal(n), 2000, 6000) * np.exp(-t / 0.004) * 0.2
    return np.tanh(x * 1.6)

def hat(open_=False):
    n = int((0.25 if open_ else 0.07) * SR); t = tt(n)
    x = hp(rng.standard_normal(n), 8000, 4)
    return x * np.exp(-t / (0.08 if open_ else 0.014)) * np.minimum(1, t / 0.0008)

def shaker():
    n = int(0.09 * SR); t = tt(n)
    return bp(rng.standard_normal(n), 4000, 11000) * (t / 0.03) * np.exp(-t / 0.025)

def sub_drop(dur=2.5):
    n = int(dur * SR); t = tt(n)
    f = 28 + 70 * np.exp(-t / 0.35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 1.0) * np.minimum(1, t / 0.003)

def swell(dur, up=True):
    """Reverse-cymbal style noise swell (or a whoosh when up=False)."""
    n = int(dur * SR); t = tt(n); k = t / dur
    x = rng.standard_normal((n, 2))
    out = np.zeros_like(x); blk = 1024
    for i in range(0, n, blk):
        kk = k[i] if up else 1 - k[i]
        fc = 400 + 9000 * kk ** 2
        out[i:i + blk] = bp(x[i:i + blk], fc * 0.6, min(fc * 1.4, 19000))
    shape = (k ** 2.2) if up else (1 - k) ** 1.5 * np.minimum(1, t / 0.08)
    return out * shape[:, None]

def bell(m, dur=2.5):
    n = int(dur * SR); t = tt(n); f = nf(m)
    x = sum(np.sin(2 * np.pi * f * r * t) * np.exp(-t * dk) * a
            for r, a, dk in ((1, 1, 1.2), (2.76, 0.45, 2.5), (5.4, 0.25, 4.0), (8.93, 0.12, 6.0)))
    return x * np.minimum(1, t / 0.002)

# ---------- harmony: Dm  Bb  F  C  (MIDI) ----------
CH = [[50, 53, 57], [46, 50, 53], [45, 48, 53], [48, 52, 55]]
def ci(t): return int(t / 2.0) % 4
OST = {0: [62, 62, 69, 62, 65, 62, 69, 65], 1: [62, 58, 65, 58, 62, 58, 65, 62],
       2: [60, 57, 65, 57, 60, 57, 65, 60], 3: [60, 55, 64, 55, 60, 55, 67, 64]}

# --- 0 .. 3.4  orbital zoom: dark strings, distant piano motif, ticking clock fades in
put(VERB, strings_pad([38, 45, 50, 53], T_SCAN + 1.0, att=1.4, cut=900), 0, 0.55)
put(DRY, lp(strings_pad([26, 38], T_SCAN + 0.8, att=1.0, cut=300), 200), 0, 0.5)
for tm, m, v in ((0.25, 74, 0.5), (1.25, 77, 0.45), (2.25, 76, 0.45), (2.75, 69, 0.35)):
    put(VERB, piano(m, 2.6, v), tm, 0.55, 0.25)
for i, b in enumerate(np.arange(0.5, T_SCAN, BEAT / 2)):
    put(DRY, tick(i % 2 == 0), b, 0.05 + 0.12 * b / T_SCAN, 0.35)
put(VERB, swell(1.6), T_SCAN - 1.6, 0.45)

# --- 3.4 .. 6.9  scan: braam, ostinato kicks in, ticking continues, bell per batch of tanks
put(DRY, braam([38, 45, 50], 3.0), T_SCAN, 0.75); put(VERB, braam([38, 45, 50], 3.0), T_SCAN, 0.35)
put(DRY, taiko(2.2, 55), T_SCAN, 0.8); put(VERB, taiko(2.2, 55), T_SCAN, 0.4)
for b in np.arange(T_SCAN, T_DIVE, BEAT / 4):
    seq = OST[ci(b)]; j = int(round((b - T_SCAN) / (BEAT / 4)))
    put(DUCK, ostinato_note(seq[j % 8], BEAT / 4 * 0.95), b, 0.42, 0.0)
for i, b in enumerate(np.arange(T_SCAN, T_DIVE, BEAT / 2)):
    put(DRY, tick(i % 2 == 0), b, 0.14, 0.35)
for b in np.arange(T_SCAN, T_DIVE, BEAT):
    KICKS.append(b); put(DRY, kick(), b, 0.7)
for k, tm in enumerate(np.linspace(T_SCAN + 0.3, T_SCAN_END, 6)):
    put(VERB, bell([86, 89, 93, 86, 91, 93][k], 1.8), tm, 0.12, -0.5 + 0.2 * k)
put(VERB, swell(1.3), T_LOCK - 1.3, 0.5)

# --- 6.9 .. 11.6  dive into tank #061: big hit, sustained strings, piano answers the analysis
put(DRY, sub_drop(2.6), T_LOCK, 0.8)
put(DRY, taiko(2.4, 50), T_LOCK, 0.9); put(VERB, taiko(2.4, 50), T_LOCK, 0.5)
put(VERB, braam([38, 45, 50, 53], 3.2), T_LOCK, 0.55)
put(VERB, strings_pad([50, 57, 62, 65], T_OUT - T_LOCK + 0.8, att=0.6, cut=2400), T_LOCK, 0.4)
for b in np.arange(T_LOCK, T_OUT, BEAT / 2):
    seq = OST[0]; j = int(round((b - T_LOCK) / (BEAT / 2)))
    put(DUCK, ostinato_note(seq[j % 8] - 12, BEAT / 2 * 0.9, 1400), b, 0.3)
for b in np.arange(T_LOCK, T_OUT, BEAT * 2):
    KICKS.append(b); put(DRY, kick(), b, 0.55)
put(VERB, bell(93, 2.4), T_SUN, 0.22, -0.4); put(VERB, bell(98, 2.0), T_SUN + 0.12, 0.12, -0.2)
for k in range(4): put(DRY, tick(True), T_MEASURE + k * 0.11, 0.22, 0.3)
put(VERB, piano(74, 2.4, 0.8), T_FILL, 0.6, 0.2); put(VERB, piano(62, 2.4, 0.7), T_FILL, 0.5, -0.2)
put(DRY, taiko(1.8, 62), T_FILL, 0.6); put(VERB, taiko(1.8, 62), T_FILL, 0.35)
put(VERB, swell(1.4), T_HUB - 1.4, 0.55)
put(VERB, swell(0.9, up=False), T_OUT, 0.35)

# --- 11.6 .. 16.6  whole hub: full drive, ostinato, drums, piano motif on top
put(DRY, braam([38, 45, 50], 3.0), T_HUB, 0.7); put(VERB, braam([38, 45, 50], 3.0), T_HUB, 0.35)
put(DRY, taiko(2.0, 55), T_HUB, 0.9); put(VERB, taiko(2.0, 55), T_HUB, 0.45)
for b in np.arange(T_OUT, T_HUB, BEAT / 2):
    put(DRY, tick(True), b, 0.12 + 0.12 * (b - T_OUT) / (T_HUB - T_OUT), 0.35)
for b in np.arange(T_HUB, T_CARD - 0.1, BEAT / 4):
    seq = OST[ci(b)]; j = int(round((b - T_HUB) / (BEAT / 4)))
    put(DUCK, ostinato_note(seq[j % 8], BEAT / 4 * 0.95, 3200), b, 0.45)
    put(DRY, shaker(), b, 0.05 + 0.04 * (j % 2), 0.45)
for b in np.arange(T_HUB, T_CARD - 0.1, 2.0):
    put(DUCK, strings_pad([m + 12 for m in CH[ci(b)]], 2.4, att=0.3, cut=2200), b, 0.3)
for b in np.arange(T_HUB, T_CARD - 0.1, BEAT):
    KICKS.append(b); put(DRY, kick(), b, 0.8)
    j = int(round((b - T_HUB) / BEAT))
    if j % 2 == 1:
        put(DRY, taiko(0.8, 90), b, 0.35, 0.2); put(VERB, taiko(0.8, 90), b, 0.2)
    put(DRY, hat(), b + BEAT / 2, 0.18, 0.3)
for b, m in zip(np.arange(T_HUB, T_CARD - 0.5, 1.0), [74, 77, 76, 81]):
    put(VERB, piano(m, 2.0, 0.7), b, 0.45, -0.25)
for b in np.arange(T_CARD - 0.75, T_CARD, BEAT / 4):
    put(DRY, taiko(0.6, 75 + 30 * (b - T_CARD + 0.75)), b, 0.3, rng.uniform(-0.3, 0.3))

# --- 16.6 .. 21  ASTRA vs EIA: wide hit, strings resolve, clock returns, final print hit
put(DRY, sub_drop(3.0), T_CARD, 0.9)
put(DRY, taiko(2.6, 48), T_CARD, 0.9); put(VERB, taiko(2.6, 48), T_CARD, 0.6)
put(VERB, braam([38, 45, 50, 57], 3.5), T_CARD, 0.55)
put(VERB, strings_pad([50, 57, 62, 65, 69], DUR - T_CARD, att=0.3, cut=2600), T_CARD, 0.42)
put(VERB, piano(74, 2.5, 0.7), T_CARD + 0.4, 0.45, -0.3)
put(VERB, piano(77, 2.5, 0.7), T_EIA_CARD, 0.45, 0.3)
put(VERB, piano(81, 2.5, 0.75), T_DELTA, 0.45, 0)
for i, b in enumerate(np.arange(T_DELTA, T_PRINT, BEAT / 2)):
    put(DRY, tick(i % 2 == 0), b, 0.16, 0.35)
put(VERB, swell(1.2), T_PRINT - 1.2, 0.5)
put(DRY, taiko(2.4, 52), T_PRINT, 0.85); put(VERB, taiko(2.4, 52), T_PRINT, 0.5)
put(DRY, sub_drop(2.0), T_PRINT, 0.6)
put(VERB, braam([38, 45, 50, 53, 57], 2.0), T_PRINT, 0.45)
put(VERB, piano(86, 2.0, 0.6), T_END + 0.25, 0.4, 0.2)
put(VERB, bell(86, 2.0), T_END + 0.25, 0.12, -0.2)

# ---------- mix ----------
# sidechain: duck the DUCK bus under every kick
g = np.ones(N)
for k in KICKS:
    i = int(k * SR); n = min(int(0.32 * SR), N - i)
    if n > 0: g[i:i + n] = np.minimum(g[i:i + n], 1 - 0.55 * np.exp(-tt(n) / 0.09))
DUCKED = DUCK * g[:, None]

# convolution reverb: stereo hall IR, darker as it decays
ir_n = int(2.8 * SR); it = tt(ir_n)
ir = rng.standard_normal((ir_n, 2)) * np.exp(-it / 0.75)[:, None]
cut = int(0.4 * SR)
ir = np.concatenate([lp(ir[:cut], 9000), lp(ir[cut:], 3500)])
ir[:int(0.012 * SR)] = 0
ir /= np.sqrt((ir ** 2).sum(0))
wet_in = VERB + 0.35 * DUCKED
wet = np.stack([fftconvolve(wet_in[:, c], ir[:, c])[:N] for c in range(2)], 1)
wet = hp(wet, 150)

mix = DRY + VERB * 0.55 + DUCKED + wet * 0.9
mix = hp(mix, 25)
mix = mix - 0.35 * lp(mix, 70) + 0.25 * bp(mix, 2000, 6000)   # tame sub, add presence
# glue: slow RMS compressor, then soft clip
env_ = np.sqrt(lp((mix ** 2).mean(1), 8).clip(0))
thr = np.percentile(env_, 70)
gain = np.where(env_ > thr, (thr / (env_ + 1e-9)) ** 0.35, 1.0)
mix = mix * gain[:, None]
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
fl = int(1.0 * SR); mix[-fl:] *= (np.linspace(1, 0, fl) ** 1.5)[:, None]
fi = int(0.05 * SR); mix[:fi] *= np.linspace(0, 1, fi)[:, None]
with wave.open('music.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print('ok', DUR)
