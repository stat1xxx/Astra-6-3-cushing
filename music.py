"""Original synthesized score for the ASTRA 6.3 Cushing clip (21 s, 120 BPM, D minor).
Cues follow render.py: orbital zoom, scan, tank lock, fill reveal, whole-hub read, EIA card."""
import numpy as np, wave
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 21.0
N = int(SR * DUR)
BEAT = 0.5
rng = np.random.default_rng(11)
# cue times (seconds), matched to render.py
T_SCAN, T_SCAN_END = 3.4, 5.9
T_DIVE, T_LOCK, T_SUN, T_MEASURE, T_FILL = 6.9, 8.2, 8.7, 9.5, 10.2
T_OUT, T_HUB = 11.6, 13.0
T_CARD, T_EIA_CARD, T_DELTA, T_PRINT, T_END = 16.6, 17.6, 18.3, 19.8, 20.0

L = np.zeros(N); R = np.zeros(N)

def add(sig, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= N or i < 0: return
    sig = sig[:N - i]
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    L[i:i + len(sig)] += sig * gain * l * 1.414
    R[i:i + len(sig)] += sig * gain * r * 1.414

def env(n, a=0.005, d=0.3):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)

def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], 'band', fs=SR, output='sos'), x)
def nf(m): return 440 * 2 ** ((m - 69) / 12)

def saw(freq, n, det=0.0):
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * freq * (1 + det) * h * t) / h for h in range(1, 12))

def kick():
    n = int(0.45 * SR); t = np.arange(n) / SR
    f = 42 + 100 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.24) + 0.25 * hp(rng.standard_normal(n), 2500) * env(n, 0.0005, 0.005)

def hat(open_=False):
    n = int((0.2 if open_ else 0.05) * SR)
    return hp(rng.standard_normal(n), 7500) * env(n, 0.0005, 0.07 if open_ else 0.012)

def snare():
    n = int(0.3 * SR); t = np.arange(n) / SR
    body = np.sin(2 * np.pi * (180 + 60 * np.exp(-t / 0.02)) * t) * env(n, 0.001, 0.05)
    return 0.5 * body + bp(rng.standard_normal(n), 1500, 7000) * env(n, 0.001, 0.09)

def bass(m, dur):
    n = int(dur * SR)
    x = saw(nf(m), n) + 0.6 * np.sin(2 * np.pi * nf(m - 12) * np.arange(n) / SR)
    return lp(x, 320) * env(n, 0.004, dur * 0.55)

def pad(chord, dur, att=0.8, cut=1200):
    n = int(dur * SR); t = np.arange(n) / SR
    x = sum(saw(nf(m), n, d) for m in chord for d in (-0.005, 0.0, 0.006))
    x = lp(x, cut)
    e = np.minimum(1, t / att) * np.clip((dur - t) / 0.5, 0, 1)
    return x * e / (len(chord) * 3)

def drone(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * nf(m) * t + rng.uniform(0, 6)) for m in (26, 38, 45))
    x *= 0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t)
    return x * np.minimum(1, t / 1.0) * np.clip((dur - t) / 0.6, 0, 1) / 3

def boom(dur=2.5, depth=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 30 + 65 * np.exp(-t / 0.15)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.9 * depth)
    x += lp(rng.standard_normal(n), 800) * env(n, 0.001, 0.3) * 0.5
    x += hp(rng.standard_normal(n), 3000) * env(n, 0.001, 0.07) * 0.3
    return x

def riser(dur, up=True):
    n = int(dur * SR); t = np.arange(n) / SR; k = t / dur
    if not up: k = 1 - k
    x = rng.standard_normal(n); out = np.zeros(n); blk = 2048
    for i in range(0, n, blk):
        fc = 300 + 7000 * k[i] ** 2
        out[i:i + blk] = bp(x[i:i + blk], fc * 0.7, min(fc * 1.3, 20000))
    tone = np.sin(2 * np.pi * np.cumsum(150 + 600 * k ** 2) / SR) * 0.2
    shape = k ** 1.6 if up else (1 - t / dur) ** 1.2 * np.minimum(1, t / 0.05)
    return (out * 0.6 + tone) * shape

def ping(m=86, dur=1.2):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * nf(m) * t) + 0.3 * np.sin(2 * np.pi * nf(m + 12) * t)
    return x * env(n, 0.002, 0.35)

def blip(m):
    n = int(0.09 * SR); t = np.arange(n) / SR
    return np.sin(2 * np.pi * nf(m) * t) * env(n, 0.001, 0.025)

def shimmer(dur=1.5):
    n = int(dur * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * nf(m) * t * (1 + 0.002 * np.sin(5 * t))) for m in (81, 86, 88, 93))
    return x * np.minimum(1, t / 0.3) * np.exp(-t / 0.6) / 4

def stinger(chord, dur=1.4):
    n = int(dur * SR)
    x = sum(saw(nf(m), n, d) for m in chord for d in (-0.004, 0.004))
    return lp(x, 2600) * env(n, 0.003, 0.4) / (len(chord) * 2)

# D minor progression: Dm Bb F C
CH = [[50, 53, 57], [46, 50, 53], [45, 48, 53, 57], [48, 52, 55]]
BS = [38, 34, 41, 36]
def chord_at(t): return int(t / 2.0) % 4

# --- 0 .. 3.4: orbital zoom: drone, soft pad, riser, slow sub pulse
add(drone(T_SCAN + 0.6), 0, 0.55)
add(pad(CH[0], 3.8, att=1.5, cut=700), 0, 0.35)
add(riser(2.4), T_SCAN - 2.4, 0.4)
for b in np.arange(0.0, T_SCAN, BEAT * 2):
    add(bass(38, 0.6), b, 0.35)

# --- 3.4 .. 6.9: scan: hit, sonar ping, groove, a blip per detected tank
add(boom(2.0), T_SCAN, 0.9)
add(ping(86), T_SCAN + 0.2, 0.35, -0.3)
add(ping(86), T_SCAN + 1.4, 0.2, 0.3)
for b in np.arange(T_SCAN, T_DIVE, BEAT):
    add(kick(), b, 0.9)
    add(hat(), b + BEAT / 2, 0.35, 0.3)
    add(hat(), b + BEAT / 4, 0.15, -0.3)
    add(bass(BS[chord_at(b)], BEAT * 0.45), b + BEAT / 2, 0.55)
    if int(round((b - T_SCAN) / BEAT)) % 2 == 1: add(snare(), b, 0.35)
for b in np.arange(T_SCAN, T_DIVE, 2.0):
    add(pad(CH[chord_at(b)], 2.3, att=0.3), b, 0.3)
scale = [62, 65, 69, 72, 74, 77, 81]
for i, ts in enumerate(np.sort(rng.uniform(T_SCAN + 0.25, T_SCAN_END, 34))):
    add(blip(scale[i % 7] + 12), ts, 0.16, -0.6 + 1.2 * (ts - T_SCAN) / (T_SCAN_END - T_SCAN))

# --- 6.9 .. 11.6: dive into tank #061, half-time, analysis cues
add(riser(T_LOCK - T_DIVE), T_DIVE, 0.5)
add(boom(2.4), T_LOCK, 0.95)
add(pad(CH[0] + [62], T_OUT - T_LOCK + 0.4, att=0.4, cut=1600), T_LOCK, 0.32)
for b in np.arange(T_LOCK, T_OUT, BEAT * 2):
    add(kick(), b, 0.75)
    add(hat(True), b + BEAT, 0.2, 0.25)
    add(bass(38, BEAT * 1.6), b, 0.45)
for b in np.arange(T_LOCK, T_OUT, BEAT / 2):
    add(hat(), b, 0.1, -0.2)
add(shimmer(), T_SUN, 0.5, -0.4)
for k in range(4): add(blip(86), T_MEASURE + k * 0.09, 0.22, 0.3)
add(boom(1.6, 0.7), T_FILL, 0.7)
add(stinger([62, 65, 69, 74]), T_FILL, 0.4)

# --- 11.6 .. 16.4: zoom out, whole hub read: full groove + arpeggio
add(riser(T_HUB - T_OUT), T_OUT, 0.5)
add(pad(CH[2], T_HUB - T_OUT + 0.3, att=0.2, cut=1400), T_OUT, 0.35)
for b in np.arange(T_OUT, T_HUB, BEAT / 2):
    add(hat(), b, 0.12 + 0.2 * (b - T_OUT) / (T_HUB - T_OUT), 0.2)
add(kick(), T_HUB - BEAT, 0.6); add(kick(), T_HUB - BEAT / 2, 0.7)
add(boom(2.0), T_HUB, 0.9)
for b in np.arange(T_HUB, T_CARD - 0.2, BEAT):
    add(kick(), b, 0.95)
    add(hat(), b + BEAT / 2, 0.38, 0.3)
    add(hat(), b + BEAT / 4, 0.16, -0.3)
    add(hat(), b + 3 * BEAT / 4, 0.12, 0.1)
    if int(round((b - T_HUB) / BEAT)) % 2 == 1: add(snare(), b, 0.4)
    c = chord_at(b)
    add(bass(BS[c], BEAT * 0.45), b + BEAT / 2, 0.6)
    add(bass(BS[c] + 12, BEAT * 0.2), b + BEAT * 0.75, 0.22)
for b in np.arange(T_HUB, T_CARD, 2.0):
    add(pad(CH[chord_at(b)], 2.3, att=0.2), b, 0.32)
for i, b in enumerate(np.arange(T_HUB, T_CARD - 0.3, BEAT / 4)):
    c = CH[chord_at(b)]
    add(blip(c[i % len(c)] + 24), b, 0.13, 0.5 * np.sin(i))
for b in np.arange(T_CARD - 0.6, T_CARD, BEAT / 4):
    add(snare(), b, 0.2)

# --- 16.6 .. 21: ASTRA vs EIA card
add(boom(3.0), T_CARD, 1.0)
add(pad([50, 57, 62, 65], DUR - T_CARD, att=0.1, cut=1800), T_CARD, 0.38)
add(stinger([62, 65, 69]), T_CARD + 0.4, 0.3, -0.4)
add(stinger([65, 69, 72]), T_EIA_CARD, 0.3, 0.4)
add(boom(1.4, 0.6), T_DELTA, 0.6)
for b in np.arange(T_DELTA, T_END, BEAT):
    add(kick(), b, 0.6)
    add(hat(), b + BEAT / 2, 0.25, 0.3)
add(riser(T_PRINT - T_DELTA - 0.2), T_DELTA + 0.2, 0.35)
add(boom(2.2), T_PRINT, 0.85)
add(stinger([62, 65, 69, 74, 77]), T_PRINT, 0.4)
add(ping(81, 1.6), T_END + 0.2, 0.25)

mix = np.stack([L, R], 1)
mix = lp(mix.T, 16000).T
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6) * 0.89
fade = np.ones(N); fl = int(1.0 * SR); fade[-fl:] = np.linspace(1, 0, fl) ** 1.5
mix *= fade[:, None]
with wave.open('music.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print('ok', DUR)
