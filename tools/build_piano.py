"""
Kinnor Piano — piano de cola de verdad para Kinnor Studio (se descarga aparte).

Fuente: Salamander Grand Piano V3 (Yamaha C5) de Alexander Holm — CC BY 3.0
        https://github.com/sfzinstruments/SalamanderGrandPiano
Lo que lo hace sonar real (y no "de juguete"):
  - 8 capas de intensidad (de las 16 originales): suave, el piano suena opaco; fuerte, brillante
  - estéreo, 44,1 kHz, la nota completa con su caída natural (hasta 18 s en los graves)
  - el volumen de cada capa respeta la grabación (no se iguala), así la dinámica es la del piano

Sale como "Kinnor GM con piano real": el mismo Kinnor GM de la app (mismos sonidos, mismas posiciones) con el
piano de cola (banco 220, programa 0) cambiado por este. Así la app solo cambia de archivo y todo lo demás sigue igual.
Uso: python3 tools/build_piano.py SALAMANDER kinnor-gm.sf2 salida.sf2
"""
import math
import os
import sys

import numpy as np
import soundfile
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
from sf2 import SF2, GEN as G, rng, u16  # noqa: E402

SRC, GM, DST = sys.argv[1:4]
RATE = 44100
NOTES = ['A0'] + [f'{n}{o}' for o in range(1, 8) for n in ('C', 'D#', 'F#', 'A')] + ['C8']
if os.environ.get('KINNOR_PRUEBA'):
    NOTES = os.environ['KINNOR_PRUEBA'].split(',')
# 8 capas (de 16) y su rango de fuerza (como el .sfz original, juntando de a dos)
LAYERS = [(2, 1, 34), (4, 35, 43), (6, 44, 50), (8, 51, 64), (10, 65, 80), (12, 81, 96), (14, 97, 112), (16, 113, 127)]
NAMES = {'C': 0, 'D#': 3, 'F#': 6, 'A': 9}


def midi(name):
    n, o = name[:-1], int(name[-1])
    return (o + 1) * 12 + NAMES[n]


def tc(seconds):
    return u16(round(1200 * math.log2(max(seconds, 0.001))))


def load(path):
    x, rate = soundfile.read(path, always_2d=True, dtype='float64')
    x = x[:, :2]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if rate != RATE:
        g = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g, axis=0)
    return x


def trim(x, seconds):
    a = np.abs(x).max(axis=1)
    peak = a.max() or 1.0
    start = max(0, int(np.argmax(a > peak * 0.01)) - int(0.002 * RATE))
    x = x[start:]
    # Termina cuando ya no se oye (−66 dB) o al largo máximo
    quiet = np.where(a[start:] > peak * 10 ** (-66 / 20))[0]
    end = min(len(x), int(seconds * RATE), (quiet[-1] + 1) if len(quiet) else len(x))
    x = x[:end].copy()
    fade = min(int(0.8 * RATE), len(x) // 3)
    if fade > 0:
        x[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    return x


def pcm(ch):
    return (np.clip(ch, -1, 1) * 32767).astype('<i2').tobytes()


sf = SF2(GM)
roots = [midi(n) for n in NOTES]
zones = []
total = 0
for i, (name, root) in enumerate(zip(NOTES, roots)):
    lo = 21 if i == 0 else (roots[i - 1] + root) // 2 + 1
    hi = 108 if i == len(roots) - 1 else (root + roots[i + 1]) // 2
    seconds = max(3.0, 18.0 - (root - 21) * 0.17)
    layers = {}
    for v, _, _ in LAYERS:
        f = os.path.join(SRC, 'Samples', f'{name}v{v}.flac')
        layers[v] = trim(load(f), seconds)
    # Una sola ganancia por nota (la de la capa más fuerte): las capas suaves quedan más bajas, como en el piano.
    loud = layers[16]
    g = 0.92 / max(float(np.max(np.abs(loud))), 1e-6)
    for v, v0, v1 in LAYERS:
        x = layers[v] * g
        # La app también baja el volumen según la fuerza (proporcional): se compensa en parte para que lo suave
        # no quede doblemente bajo
        center = (v0 + v1) / 2
        x = x * min((127.0 / center) ** 0.75, 0.97 / max(float(np.max(np.abs(x))), 1e-6))
        for ci, pan in ((0, -500), (1, 500)):
            sid = sf.add_sample(f'P{root}v{v}{"LR"[ci]}', pcm(x[:, ci]), RATE, root)
            total += len(x) * 2
            zones.append([(G['keyRange'], rng(0 if i == 0 else lo, 127 if i == len(roots) - 1 else hi)),
                          (G['velRange'], rng(v0, v1)), (G['pan'], u16(pan)),
                          (G['releaseVolEnv'], tc(0.38)), (G['sampleID'], sid)])
    print(f'{name:4s} {root:3d}  {seconds:4.1f} s  {total // 1_000_000} MB')
inst = sf.add_instrument('Piano de Cola V3', zones)
# El preset 220:0 de Kinnor GM ahora usa el piano nuevo (las posiciones de todos los sonidos quedan iguales)
idx = sf.find_preset(220, 0)
assert idx is not None, 'Kinnor GM sin piano de cola (220:0)'
pbag, pgen = sf.rec['pbag'], sf.rec['pgen']
b0 = sf.rec['phdr'][idx][3]
b1 = sf.rec['phdr'][idx + 1][3] if idx + 1 < len(sf.rec['phdr']) else len(pbag)
changed = 0
for b in range(b0, b1):
    g0 = pbag[b][0]
    g1 = pbag[b + 1][0] if b + 1 < len(pbag) else len(pgen)
    for g in range(g0, g1):
        if pgen[g][0] == G['instrument']:
            pgen[g] = (G['instrument'], inst)
            changed += 1
assert changed, 'No se pudo cambiar el piano'
sf.save(DST)
print('Kinnor Piano: %d MB' % (os.path.getsize(DST) // 1_000_000))
