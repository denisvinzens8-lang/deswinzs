#!/usr/bin/env python3
"""Deswinzs – 30s příběh ze skateparku (voiceover + hudba + animace).

Použití:
  python3 make_video.py --vo-dir <složka s wav voiceoverem> --out deswinzs_pribeh.mp4

Voiceover se generuje Piperem (cs_CZ-jirka-medium) z vo_lines.json, viz README.
"""
import argparse, json, math, os, random, subprocess, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1080, 1920, 30
SR = 44100
GROUND = 1460           # y, kde jezdí kolečka
S = 1.55                # měřítko postav

ANTON = os.path.join(HERE, "fonts", "Anton-Regular.ttf")
MONT = os.path.join(HERE, "fonts", "Montserrat.ttf")

YELLOW = (255, 226, 74)
RED = (235, 40, 50)
WHITE = (255, 255, 255)
INK = (10, 7, 16)
GLOW = (255, 128, 50)

# ----------------------------------------------------------------- timeline
GAPS = {"hook": 0.15, "fall": 0.15, "poser": 0.2, "quit": 0.3, "guy": 0.85, "land": 0.4, "now": 0.0}
START = 0.1


def read_wav(path):
    with wave.open(path) as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if ch == 2:
        a = a.reshape(-1, 2).mean(1)
    assert sr == SR, f"{path}: čekám {SR} Hz"
    return a


def build_timeline(vo_dir):
    lines = json.load(open(os.path.join(HERE, "vo_lines.json")))
    t = START
    for l in lines:
        l["audio"] = read_wav(os.path.join(vo_dir, l["id"] + ".wav"))
        l["start"] = t
        l["dur"] = len(l["audio"]) / SR
        l["end"] = t + l["dur"]
        # časování slov: úměrně délce slova + pauza za interpunkcí
        words = l["text"].split()
        wts = [len(w.strip(".,:!?")) + 1.2 + (2.2 if w[-1] in ".,:!?" else 0) for w in words]
        tot = sum(wts)
        acc = l["start"]
        l["words"] = []
        for w, wt in zip(words, wts):
            d = l["dur"] * wt / tot
            l["words"].append({"w": w, "s": acc, "e": acc + d})
            acc += d
        t = l["end"] + GAPS[l["id"]]
    total = round(lines[-1]["end"] + 0.55, 2)
    return {l["id"]: l for l in lines}, lines, total


# ----------------------------------------------------------------- audio
def synth_audio(L, lines, total, out_wav):
    n = int(total * SR) + SR
    tt = np.arange(n) / SR
    music = np.zeros(n, np.float32)
    sfx = np.zeros(n, np.float32)
    rng = np.random.default_rng(7)

    def add(buf, t0, sig, g=1.0):
        i = int(t0 * SR)
        if i >= n:
            return
        j = min(n, i + len(sig))
        buf[i:j] += g * sig[: j - i]

    def ts(d):
        return np.arange(int(d * SR)) / SR

    def kick():
        x = ts(0.45)
        f = 45 + 110 * np.exp(-x / 0.035)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / 0.16)

    def b808(f0, d=0.9):
        x = ts(d)
        f = f0 * (1 + 1.2 * np.exp(-x / 0.03))
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / 0.55)
        s[-2000:] *= np.linspace(1, 0, 2000)
        return np.tanh(2.6 * s) * 0.8

    def snare():
        x = ts(0.3)
        nz = rng.standard_normal(len(x))
        nz = np.diff(nz, prepend=0)
        return (0.55 * nz * np.exp(-x / 0.09) + 0.6 * np.sin(2 * np.pi * 190 * x) * np.exp(-x / 0.05))

    def hat(op=False):
        x = ts(0.25 if op else 0.06)
        nz = np.diff(np.diff(rng.standard_normal(len(x)), prepend=0), prepend=0)
        return 0.25 * nz * np.exp(-x / (0.08 if op else 0.018))

    def bell(f, d=1.4):
        x = ts(d)
        return (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x / 0.15)) * np.exp(-x / 0.45) * (1 - np.exp(-x / 0.004))

    def noise_burst(d, tau, hp=1):
        x = ts(d)
        nz = rng.standard_normal(len(x))
        for _ in range(hp):
            nz = np.diff(nz, prepend=0)
        return nz * np.exp(-x / tau)

    def lowpass(sig, cutoff):
        sp = np.fft.rfft(sig)
        fr = np.fft.rfftfreq(len(sig), 1 / SR)
        sp *= 1 / (1 + (fr / cutoff) ** 4)
        return np.fft.irfft(sp, len(sig)).astype(np.float32)

    beat = 60 / 140
    bar = 4 * beat
    land_t = L["land"]["start"] - 0.12          # dopad = drop
    quit_t = L["quit"]["start"] - 0.05
    guy_t = L["guy"]["start"]
    riser_t = land_t - 1.35

    # --- pad (Cm – Ab – Fm – G), 2 takty na akord
    chords = [[130.81, 155.56, 196.0], [103.83, 130.81, 155.56], [87.31, 103.83, 130.81], [98.0, 123.47, 146.83]]
    roots = [65.41, 51.91, 43.65, 49.0]
    pad = np.zeros(n, np.float32)
    nbars = int(total / bar) + 2
    for b in range(0, nbars, 2):
        ci = (b // 2) % 4
        t0 = b * bar
        x = ts(2 * bar + 0.3)
        env = np.minimum(1, x / 0.35) * np.minimum(1, (2 * bar + 0.3 - x) / 0.3)
        s = np.zeros(len(x))
        for f in chords[ci]:
            for det in (0.997, 1.0, 1.004):
                s += ((x * f * det) % 1.0) * 2 - 1
        add(pad, t0, (s * env / 9).astype(np.float32))
    pad = lowpass(pad, 900)
    padenv = np.ones(n)
    padenv[(tt > riser_t) & (tt < land_t)] = 0.55
    music += 0.55 * pad * padenv

    # --- bell melodie + echo
    mel = [(0, 783.99), (1.5, 622.25), (3, 698.46), (4, 523.25), (5.5, 622.25), (6.5, 783.99), (7, 932.33)]
    bells = np.zeros(n, np.float32)
    for b in range(0, nbars, 2):
        for off, f in mel:
            t0 = b * bar + off * beat
            if t0 > total or (quit_t < t0 < guy_t) or (riser_t < t0 < land_t):
                continue
            g = 0.18 if guy_t <= t0 < land_t else 0.22
            add(bells, t0, bell(f).astype(np.float32), g)
    d = int(0.75 * beat * SR)
    echo = bells.copy()
    for k in range(1, 4):
        echo[d * k:] += bells[: n - d * k] * (0.38 ** k)
    music += echo

    # --- bicí: sekce A (začátek → quit) a E (drop → konec)
    def drums(a, b, full):
        tb = math.floor(a / bar) * bar
        bi = 0
        while tb < b:
            for k in (0, 2.75) if full else (0,):
                t0 = tb + k * beat
                if a <= t0 < b:
                    add(music, t0, kick(), 0.8)
                    ci = int(t0 / (2 * bar)) % 4
                    add(music, t0, b808(roots[ci], 1.2 if k == 0 else 0.6), 0.55)
            t0 = tb + 2 * beat
            if a <= t0 < b:
                add(music, t0, snare(), 0.55)
            hstep = 0.5
            k = 0.0
            while k < 4:
                t0 = tb + k * beat
                if a <= t0 < b:
                    add(music, t0, hat(), 0.5 if full else 0.35)
                roll = full and bi % 2 == 1 and 3.0 <= k < 4
                k += 0.125 if roll else hstep
            tb += bar
            bi += 1

    drums(0.0, quit_t, full=False)
    drums(land_t, total, full=True)

    # --- riser + snare roll před dopadem
    x = ts(land_t - riser_t)
    p = x / x[-1]
    sweep = np.sin(2 * np.pi * np.cumsum(200 + 1400 * p ** 2) / SR) * 0.15 * p
    nz = np.diff(rng.standard_normal(len(x)), prepend=0) * 0.25 * p ** 2
    add(music, riser_t, (sweep + nz).astype(np.float32))
    t0 = riser_t
    while t0 < land_t - 0.05:
        pr = (t0 - riser_t) / (land_t - riser_t)
        add(music, t0, snare(), 0.15 + 0.4 * pr)
        t0 += beat / (2 if pr < 0.4 else 4 if pr < 0.75 else 8)

    # --- SFX
    def impact(t0, g=1.0):
        add(sfx, t0, kick(), 0.9 * g)
        add(sfx, t0, noise_burst(0.25, 0.05, 1).astype(np.float32), 0.5 * g)

    def whoosh(t0, d=0.45, g=0.35):
        x = ts(d)
        env = np.sin(np.pi * x / d) ** 2
        add(sfx, t0 - d * 0.6, (np.diff(rng.standard_normal(len(x)), prepend=0) * env).astype(np.float32), g)

    def boom(t0):
        x = ts(2.0)
        sub = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-x / 0.08)) / SR) * np.exp(-x / 0.7)
        add(sfx, t0, np.tanh(2 * sub).astype(np.float32), 0.9)
        add(sfx, t0, noise_burst(1.2, 0.35, 1).astype(np.float32), 0.35)

    boom(0.0)
    for ct in EVENTS["crashes"]:
        whoosh(ct - 0.15, 0.5, 0.3)
        impact(ct)
    impact(EVENTS["stamp"], 1.1)
    add(sfx, EVENTS["stamp"], noise_burst(0.1, 0.02, 2).astype(np.float32), 0.6)
    whoosh(EVENTS["jump"] + 0.3, 0.7, 0.45)
    boom(land_t)
    add(sfx, land_t, noise_burst(0.6, 0.12, 2).astype(np.float32), 0.4)
    impact(L["now"]["start"] - 0.05, 0.7)

    # --- voiceover + ducking
    vo = np.zeros(n, np.float32)
    for l in lines:
        add(vo, l["start"], l["audio"])
    vo /= max(1e-6, np.abs(vo).max()) / 0.95
    env = np.convolve(np.abs(vo), np.ones(2205) / 2205, mode="same")
    env = np.convolve(env, np.ones(8820) / 8820, mode="same")
    env /= env.max()
    duck = 1 - 0.6 * np.clip(env * 3, 0, 1)

    music /= max(1e-6, np.abs(music).max())
    sfx /= max(1e-6, np.abs(sfx).max())
    mix = vo * 1.0 + music * 0.32 * duck + sfx * 0.55
    mix = mix[: int(total * SR)]
    fade = int(0.4 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32000).astype(np.int16).tobytes())


# ----------------------------------------------------------------- kreslení scény
def lerp(a, b, p):
    return a + (b - a) * p


def clamp01(x):
    return max(0.0, min(1.0, x))


def ease_out(p):
    p = clamp01(p)
    return 1 - (1 - p) ** 3


def ease_io(p):
    p = clamp01(p)
    return p * p * (3 - 2 * p)


def make_background():
    y = np.linspace(0, 1, H)[:, None]
    stops = [(0.0, (8, 8, 26)), (0.35, (40, 20, 70)), (0.58, (150, 45, 85)), (0.70, (255, 105, 60)), (0.76, (255, 175, 90)), (1.0, (255, 190, 110))]
    ys = np.linspace(0, 1, H)
    img = np.zeros((H, W, 3), np.float32)
    for i in range(3):
        img[:, :, i] = np.interp(ys, [p for p, _ in stops], [c[i] for _, c in stops])[:, None]
    bg = Image.fromarray(img.astype(np.uint8))

    # slunce + záře
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((540 - 520, 1330 - 520, 540 + 520, 1330 + 520), fill=(255, 150, 70, 90))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    bg = Image.alpha_composite(bg.convert("RGBA"), glow)
    d = ImageDraw.Draw(bg)
    d.ellipse((540 - 270, 1320 - 270, 540 + 270, 1320 + 270), fill=(255, 214, 140, 255))
    # pruhy přes slunce (retro)
    for i, yy in enumerate(range(1250, 1460, 34)):
        d.rectangle((0, yy, W, yy + 4 + i * 2), fill=None)

    # hvězdy
    rnd = random.Random(3)
    for _ in range(90):
        x, yy = rnd.randrange(W), rnd.randrange(0, 700)
        r = rnd.choice([1, 1, 2])
        d.ellipse((x - r, yy - r, x + r, yy + r), fill=(255, 255, 255, rnd.randrange(80, 220)))

    # město v dálce
    city = (52, 22, 48, 255)
    x = 0
    while x < W:
        bw = rnd.randrange(40, 110)
        bh = rnd.randrange(60, 260)
        d.rectangle((x, GROUND - 40 - bh, x + bw, GROUND), fill=city)
        if rnd.random() < 0.25:  # věž
            d.polygon([(x + bw * 0.3, GROUND - 40 - bh), (x + bw * 0.5, GROUND - 40 - bh - 90), (x + bw * 0.7, GROUND - 40 - bh)], fill=city)
        for wy in range(GROUND - 30 - bh, GROUND - 50, 26):
            for wx in range(x + 8, x + bw - 10, 18):
                if rnd.random() < 0.18:
                    d.rectangle((wx, wy, wx + 6, wy + 9), fill=(255, 190, 110, 200))
        x += bw + rnd.randrange(0, 12)

    sil = (14, 9, 20, 255)
    # plot
    for fx in range(0, W, 46):
        d.line((fx, GROUND - 120, fx, GROUND), fill=(30, 14, 34, 255), width=3)
    d.line((0, GROUND - 120, W, GROUND - 120), fill=(30, 14, 34, 255), width=4)
    d.line((0, GROUND - 60, W, GROUND - 60), fill=(30, 14, 34, 255), width=3)

    # lampy
    for lx in (150, 960):
        d.rectangle((lx - 6, 880, lx + 6, GROUND), fill=sil)
        x2 = lx + 70 * (1 if lx < 540 else -1)
        d.rectangle((min(lx - 6, x2), 880, max(lx + 6, x2), 892), fill=sil)
    lamp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lamp)
    for lx in (150 + 60, 960 - 60):
        ld.polygon([(lx - 16, 895), (lx + 16, 895), (lx + 150, GROUND), (lx - 150, GROUND)], fill=(255, 220, 160, 38))
        ld.ellipse((lx - 40, 860, lx + 40, 940), fill=(255, 230, 170, 160))
    lamp = lamp.filter(ImageFilter.GaussianBlur(14))
    bg = Image.alpha_composite(bg, lamp)
    d = ImageDraw.Draw(bg)
    for lx in (150 + 60, 960 - 60):
        d.rectangle((lx - 18, 890, lx + 18, 900), fill=(255, 245, 210, 255))

    # quarter pipe vpravo
    qp = [(760, GROUND)]
    for i in range(0, 41):
        a = i / 40
        qp.append((760 + 320 * a, GROUND - 260 * (1 - math.cos(a * math.pi / 2))))
    qp += [(W, GROUND - 260), (W, GROUND)]
    d.polygon(qp, fill=sil)
    d.rectangle((1040, GROUND - 300, W, GROUND - 255), fill=sil)
    d.line((1040, GROUND - 262, W, GROUND - 262), fill=(255, 170, 90, 255), width=3)  # coping odlesk

    # funbox vlevo
    d.polygon([(0, GROUND), (80, GROUND - 100), (440, GROUND - 100), (560, GROUND)], fill=sil)
    d.line((80, GROUND - 100, 440, GROUND - 100), fill=(255, 150, 80, 255), width=3)
    # rail
    d.rectangle((600, GROUND - 70, 740, GROUND - 62), fill=sil)
    d.rectangle((612, GROUND - 66, 620, GROUND), fill=sil)
    d.rectangle((720, GROUND - 66, 728, GROUND), fill=sil)

    # země (beton)
    gy = np.linspace(0, 1, H - GROUND)[:, None]
    gcol = np.zeros((H - GROUND, W, 3), np.float32)
    for i, (a, b) in enumerate(zip((44, 22, 34), (12, 8, 14))):
        gcol[:, :, i] = (a + (b - a) * gy).repeat(W, 1)
    bgn = np.array(bg.convert("RGB")).astype(np.float32)
    bgn[GROUND:] = gcol
    # odraz slunce na betonu
    xs = np.abs(np.arange(W) - 540)[None, :]
    refl = np.exp(-(xs / 260) ** 2) * np.exp(-np.linspace(0, 4, H - GROUND))[:, None] * 70
    bgn[GROUND:, :, 0] += refl
    bgn[GROUND:, :, 1] += refl * 0.55
    bgn[GROUND:, :, 2] += refl * 0.3
    bg = Image.fromarray(np.clip(bgn, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(bg)
    d.line((0, GROUND, W, GROUND), fill=(255, 150, 80), width=2)
    for k in range(1, 7):  # spáry betonu (perspektiva)
        yy = GROUND + int(18 * k ** 1.7)
        d.line((0, yy, W, yy), fill=(26, 14, 26), width=2)
    return bg


def rotate_pts(pts, ang, s, pivot, flip=1):
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for x, y in pts:
        x *= flip
        ly = y + 100
        rx = x * ca - ly * sa
        ry = x * sa + ly * ca
        out.append((pivot[0] + rx * s, pivot[1] + ry * s))
    return out


class Fig:
    """Seznam primitiv v lokálních souřadnicích (pivot = (0,-100), y nahoru záporné)."""

    def __init__(self):
        self.lines, self.circles, self.polys, self.ellipses = [], [], [], []

    def draw(self, d, s, pivot, ang=0, flip=1, col=INK, grow=0):
        for pts, wdt in self.lines:
            P = rotate_pts(pts, ang, s, pivot, flip)
            d.line(P, fill=col, width=max(1, int(wdt * s + grow * 2)), joint="curve")
            for p in (P[0], P[-1]):
                r = (wdt * s + grow * 2) / 2
                d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=col)
        for (cx, cy), r in self.circles:
            (P,) = rotate_pts([(cx, cy)], ang, s, pivot, flip)
            rr = r * s + grow
            d.ellipse((P[0] - rr, P[1] - rr, P[0] + rr, P[1] + rr), fill=col)
        for (cx, cy), rx, ry in self.ellipses:
            (P,) = rotate_pts([(cx, cy)], ang, s, pivot, flip)
            d.ellipse((P[0] - rx * s - grow, P[1] - ry * s - grow, P[0] + rx * s + grow, P[1] + ry * s + grow), fill=col)
        for pts in self.polys:
            P = rotate_pts(pts, ang, s, pivot, flip)
            if grow:
                d.line(P + [P[0]], fill=col, width=int(grow * 2), joint="curve")
            d.polygon(P, fill=col)


def scooter_fig(spin=0.0):
    f = Fig()
    c = math.cos(spin)
    ax = 40

    def sx(x):
        return ax + (x - ax) * c

    f.polys.append([(sx(-56), -34), (sx(40), -34), (sx(40), -24), (sx(-56), -24)])
    f.lines.append(([(sx(-56), -30), (sx(-64), -18)], 4))
    f.ellipses.append(((sx(-48), -13), max(3, 13 * abs(c)), 13))
    f.circles.append(((44, -13), 13))
    f.lines.append(([(44, -13), (38, -165)], 8))
    f.lines.append(([(28, -165), (50, -165)], 9))
    return f


def rider_fig(c=0.2, lift=0.0, arms_up=0.0, head_down=0.0):
    f = Fig()
    bf, ff = (-30, -36 - lift), (6, -36 - lift)
    bk, fk = (-16, -82 + 28 * c - lift * 0.4), (24, -84 + 28 * c - lift * 0.4)
    hip = (-12, -125 + 40 * c)
    sh = (8, -192 + 50 * c)
    head = (18 + 10 * head_down, -218 + 50 * c + 14 * head_down)
    hand = (40, -165)
    if arms_up:
        hand = (lerp(40, 20, arms_up), lerp(-165, -275, arms_up))
    el = ((sh[0] + hand[0]) / 2 - 8, (sh[1] + hand[1]) / 2 + 14 * (1 - arms_up))
    f.lines += [([bf, bk, hip], 17), ([ff, fk, hip], 17), ([hip, sh], 28), ([sh, el, hand], 13)]
    f.circles.append((head, 21))
    # kšiltovka
    f.polys.append([(head[0] - 20, head[1] - 6), (head[0] + 36, head[1] - 4), (head[0] + 18, head[1] - 14), (head[0] - 18, head[1] - 22)])
    return f


def walker_fig(ph, cap_back=False, hand_bar=False):
    f = Fig()
    hip = (0, -125 + 3 * abs(math.sin(ph)))
    sh = (6, -192 + 3 * abs(math.sin(ph)))
    head = (14, -218 + 3 * abs(math.sin(ph)))
    f1 = (22 * math.sin(ph), -6 + max(0, -10 * math.cos(ph)))
    f2 = (-22 * math.sin(ph), -6 + max(0, 10 * math.cos(ph)))
    k1 = ((hip[0] + f1[0]) / 2 + 8, (hip[1] + f1[1]) / 2)
    k2 = ((hip[0] + f2[0]) / 2 + 8, (hip[1] + f2[1]) / 2)
    hand1 = (40, -150) if hand_bar else (20 * math.sin(ph + math.pi), -110)
    f.lines += [([f1, k1, hip], 17), ([f2, k2, hip], 17), ([hip, sh], 28), ([sh, hand1], 13), ([sh, (-16 * math.sin(ph + math.pi), -112)], 13)]
    f.circles.append((head, 21))
    if cap_back:
        f.polys.append([(head[0] + 20, head[1] - 6), (head[0] - 34, head[1] - 4), (head[0] - 16, head[1] - 14), (head[0] + 18, head[1] - 22)])
    else:
        f.polys.append([(head[0] - 20, head[1] - 6), (head[0] + 36, head[1] - 4), (head[0] + 18, head[1] - 14), (head[0] - 18, head[1] - 22)])
    return f


def sitter_fig(sad=1.0, cap_back=False, look=0.0):
    """Sedící postava; pivot (0,-100) = sedací bod."""
    f = Fig()
    o = 100
    hip = (0, -o)
    knee = (42, -o + 2)
    foot = (48, -o + 80)
    sh = (lerp(8, 24, sad) - 10 * look, -o - lerp(70, 62, sad))
    head = (lerp(16, 40, sad) - 14 * look, -o - lerp(96, 76, sad))
    hand = (38, -o - 4)
    el = ((sh[0] + hand[0]) / 2 - 2, (sh[1] + hand[1]) / 2 + 4)
    f.lines += [([hip, knee, foot], 17), ([hip, sh], 28), ([sh, el, hand], 13)]
    f.circles.append((head, 21))
    if cap_back:
        f.polys.append([(head[0] + 20, head[1] - 6), (head[0] - 34, head[1] - 4), (head[0] - 16, head[1] - 14), (head[0] + 18, head[1] - 22)])
    else:
        f.polys.append([(head[0] - 20, head[1] - 6), (head[0] + 36, head[1] - 4), (head[0] + 18, head[1] - 14), (head[0] - 18, head[1] - 22)])
    return f


def draw_with_glow(base, items, glow_col=GLOW, glow_amt=1.0):
    """items: list of (fig, pivot, ang, flip, scale). Kreslí siluety s teplou září okolo."""
    lay = Image.new("L", (W, H), 0)
    ld = ImageDraw.Draw(lay)
    for fig, pivot, ang, flip, s in items:
        fig.draw(ld, s, pivot, ang, flip, col=255)
    bbox = lay.getbbox()
    if not bbox:
        return
    pad = 40
    bb = (max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(W, bbox[2] + pad), min(H, bbox[3] + pad))
    crop = lay.crop(bb)
    g = crop.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(9))
    g = g.point(lambda v: int(v * 0.85 * glow_amt))
    region = base.crop(bb)
    region.paste(Image.new("RGB", region.size, glow_col), (0, 0), g)
    region.paste(Image.new("RGB", region.size, INK), (0, 0), crop)
    base.paste(region, bb[:2])


def shadow(d, x, w=150, a=0.6):
    d.ellipse((x - w / 2, GROUND - 8, x + w / 2, GROUND + 10), fill=(int(8 * a), 4, 10))


# ----------------------------------------------------------------- text
_font_cache = {}


def font(path, size, wght=None):
    key = (path, int(size), wght)
    if key not in _font_cache:
        f = ImageFont.truetype(path, int(size))
        if wght:
            try:
                f.set_variation_by_axes([wght])
            except Exception:
                pass
        _font_cache[key] = f
    return _font_cache[key]


def text_img(txt, size, fill=WHITE, stroke=10, stroke_fill=(0, 0, 0), path=ANTON, wght=None, spacing=0):
    f = font(path, size, wght)
    if spacing:
        widths = [f.getbbox(ch)[2] - f.getbbox(ch)[0] if ch != " " else size * 0.3 for ch in txt]
        tw = int(sum(widths) + spacing * (len(txt) - 1)) + stroke * 2 + 10
    else:
        bb = f.getbbox(txt, stroke_width=stroke)
        tw = bb[2] - bb[0] + 10
    th = int(size * 1.45) + stroke * 2
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if spacing:
        x = stroke + 4
        for ch, wd in zip(txt, widths):
            d.text((x, stroke + 4), ch, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
            x += wd + spacing
    else:
        d.text((5 - f.getbbox(txt, stroke_width=stroke)[0], stroke + 4), txt, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return im.crop(im.getbbox())


def paste_center(base, im, cx, cy, scale=1.0, rot=0.0, alpha=1.0):
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    if rot:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 1:
        a = im.getchannel("A").point(lambda v: int(v * alpha))
        im = im.copy()
        im.putalpha(a)
    base.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))


def make_chunks(lines):
    chunks = []
    for l in lines:
        cur = []
        for w in l["words"]:
            cur.append(w)
            if len(cur) == 3 or w["w"][-1] in ".,:!?":
                chunks.append({"words": cur, "s": cur[0]["s"], "e": cur[-1]["e"], "line": l["id"]})
                cur = []
        if cur:
            chunks.append({"words": cur, "s": cur[0]["s"], "e": cur[-1]["e"], "line": l["id"]})
    for a, b in zip(chunks, chunks[1:]):
        a["e"] = min(b["s"], a["e"] + 0.35)
    chunks[-1]["e"] += 0.2
    return chunks


SPECIAL = {"TALENT.": "strike", "PROČ.": "big", "LEKCE": "box", "POZÉR,": "red", "DAL.": "big"}


def draw_captions(ov, t, chunks, cy=560):
    for ch in chunks:
        if ch["s"] - 0.03 <= t < ch["e"]:
            break
    else:
        return
    if ch["line"] == "now" and ch["words"][0]["w"].upper().startswith("NAPIŠ"):
        return  # CTA kreslí vlastní box
    pop = 1 + 0.18 * (1 - ease_out((t - ch["s"]) / 0.12))
    size = 118 if ch["line"] != "land" else 150
    imgs = []
    for w in ch["words"]:
        up = w["w"].upper()
        active = t >= w["s"] - 0.02
        kind = SPECIAL.get(up)
        col = YELLOW if (w["s"] - 0.02 <= t < w["e"] + 0.05) else WHITE
        if kind == "red" and active:
            col = RED
        sz = size * (1.35 if kind == "big" and active else 1)
        im = text_img(up, sz, fill=col)
        if kind == "strike" and t > w["e"] - 0.05:
            d = ImageDraw.Draw(im)
            p = ease_out((t - (w["e"] - 0.05)) / 0.2)
            d.line((0, im.height * 0.55, im.width * p, im.height * 0.45), fill=RED, width=16)
        imgs.append(im)
    # zalomení do řádků
    rows, cur, cw = [], [], 0
    for im in imgs:
        if cur and cw + im.width + 26 > 960:
            rows.append(cur)
            cur, cw = [], 0
        cur.append(im)
        cw += im.width + 26
    rows.append(cur)
    rh = [max(i.height for i in r) for r in rows]
    tot = sum(rh) + 10 * (len(rows) - 1)
    y = cy - tot * pop / 2
    for r, h in zip(rows, rh):
        rw = sum(i.width for i in r) + 26 * (len(r) - 1)
        x = W / 2 - rw * pop / 2
        for im in r:
            paste_center(ov, im, x + im.width * pop / 2, y + h * pop / 2, scale=pop)
            x += (im.width + 26) * pop
        y += (h + 10) * pop


# ----------------------------------------------------------------- render
EVENTS = {}


def compute_events(L):
    f = L["fall"]
    n = 3
    cyc = (L["poser"]["start"] - f["start"] + 0.1) / n
    EVENTS["fall_start"] = f["start"] - 0.1
    EVENTS["fall_cycle"] = cyc
    EVENTS["crashes"] = [EVENTS["fall_start"] + i * cyc + 0.55 * cyc for i in range(n)]
    pz = [w for w in L["poser"]["words"] if w["w"].lower().startswith("pozér")][0]
    EVENTS["stamp"] = pz["s"]
    EVENTS["land"] = L["land"]["start"] - 0.12
    EVENTS["jump"] = EVENTS["land"] - 0.85


def render(L, lines, total, out_mp4, audio_wav, stills=None):
    bg = make_background()
    chunks = make_chunks(lines)
    rng = np.random.default_rng(1)
    grains = [rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.75 * np.clip((((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2), 0, 1) ** 1.6
    vig = vig.astype(np.float32)[:, :, None]

    T = {k: L[k]["start"] for k in L}
    t_fall = EVENTS["fall_start"]
    t_poser = T["poser"] - 0.05
    t_quit = T["quit"] - 0.05
    t_guy = T["guy"] - 0.05
    t_jump = EVENTS["jump"]
    t_ride = t_jump - 0.6
    t_land = EVENTS["land"]
    t_now = T["now"] - 0.05

    # HAHA bubliny
    rnd = random.Random(5)
    hahas = []
    for i in range(9):
        hahas.append({"t": 0.25 + i * 0.36, "x": rnd.choice([rnd.randint(170, 380), rnd.randint(700, 910)]), "y": rnd.randint(860, 1300),
                      "rot": rnd.uniform(-18, 18), "txt": rnd.choice(["HAHA", "HAHAHA", "LOL", "HAHA", "XD"]), "size": rnd.randint(70, 110)})
    haha_imgs = [text_img(h["txt"], h["size"], fill=WHITE if h["txt"] != "LOL" else RED, stroke=8) for h in hahas]

    stamp = text_img("POZÉR", 230, fill=RED, stroke=0)
    stamp_box = Image.new("RGBA", (stamp.width + 80, stamp.height + 70), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp_box)
    sd.rounded_rectangle((6, 6, stamp_box.width - 6, stamp_box.height - 6), radius=24, outline=RED, width=14)
    stamp_box.alpha_composite(stamp, (40, 35))
    tw_stamp = text_img("TAILWHIP", 120, fill=(70, 255, 140), stroke=8)

    # telefony
    def phone_img():
        pw, ph = 190, 360
        im = Image.new("RGBA", (pw + 40, ph + 260), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((20, 0, 20 + pw, ph), radius=28, fill=(12, 12, 16))
        d.rounded_rectangle((32, 14, 8 + pw, ph - 14), radius=18, fill=(190, 215, 255))
        d.ellipse((48, 34, 70, 56), fill=RED)
        d.text((78, 30), "REC", font=font(MONT, 26, 800), fill=RED)
        d.line((60, ph - 70, 170, ph - 70), fill=(120, 140, 190), width=4)
        d.ellipse((0, ph - 40, 120, ph + 70), fill=(24, 14, 26))  # ruka
        d.rectangle((25, ph + 20, 105, ph + 260), fill=(24, 14, 26))
        return im
    phone = phone_img()

    logo = text_img("DESWINZS", 210, fill=WHITE, stroke=0)
    logo_glow = Image.new("RGBA", (logo.width + 120, logo.height + 120), (0, 0, 0, 0))
    lg = Image.new("RGBA", logo_glow.size, (0, 0, 0, 0))
    lg.paste(Image.new("RGBA", logo.size, YELLOW + (255,)), (60, 60), logo)
    logo_glow = lg.filter(ImageFilter.GaussianBlur(22))
    sub = text_img("JEZDI S DENISEM", 58, fill=YELLOW, stroke=0, path=MONT, wght=800, spacing=10)
    cta_txt = text_img("NAPIŠ „LEKCE“ DO DM", 112, fill=(0, 0, 0), stroke=0)

    sparks = [(rng.uniform(-1, 1) * 900, -rng.uniform(300, 1300), rng.uniform(0.5, 1.0)) for _ in range(46)]

    nframes = int(round(total * FPS))
    ff = None
    if not stills:
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-i", audio_wav, "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p",
                               "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "44100",
                               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out_mp4], stdin=subprocess.PIPE)
    frames = stills if stills else range(nframes)
    for fi in frames:
        t = fi / FPS
        world = bg.copy()
        wd = ImageDraw.Draw(world)
        items = []
        zoom, cx, cy = 1.0, W / 2, H / 2
        sat, tint, flash, shake, dark = 1.0, None, 0.0, 0.0, 0.0
        glow_amt = 1.0

        if t < t_fall:  # ---------------- HOOK: ležím na zemi, všichni se smějí
            p = t / t_fall
            shadow(wd, 560, 300)
            items.append((rider_fig(0.3), (560, GROUND - 22 * S), 84, 1, S))
            items.append((scooter_fig(0), (800, GROUND - 10 * S), -12, -1, S))
            zoom = lerp(1.55, 1.12, ease_io(p))
            cx, cy = 600, lerp(1380, 1200, ease_io(p))
            shake = max(0, 1 - t / 0.35) * 30
            tint = (RED, 0.35 * (1 - ease_io(p)) + 0.1)
            flash = max(0, 1 - t / 0.12)
        elif t < t_poser:  # ---------------- 50 pádů
            cyc = EVENTS["fall_cycle"]
            k = int((t - t_fall) / cyc)
            u = (t - t_fall - k * cyc) / cyc
            x0 = 160 + 60 * (k % 2)
            if u < 0.25:
                x = lerp(x0, x0 + 250, u / 0.25)
                shadow(wd, x)
                items.append((rider_fig(0.25), (x, GROUND - 100 * S), 0, 1, S))
                items.append((scooter_fig(0), (x, GROUND - 100 * S), 0, 1, S))
            elif u < 0.55:
                q = (u - 0.25) / 0.30
                x = lerp(x0 + 250, x0 + 470, q)
                hgt = 300 * math.sin(math.pi * q)
                shadow(wd, x, 120 - hgt * 0.2)
                pv = (x, GROUND - 100 * S - hgt)
                items.append((scooter_fig(q * math.pi * 1.5), pv, 8 * q, 1, S))
                items.append((rider_fig(0.5, lift=30 * math.sin(math.pi * q)), pv, 18 * q, 1, S))
            else:
                q = (u - 0.55) / 0.45
                e = ease_out(q / 0.35)
                x = x0 + 470 + 90 * e
                shadow(wd, x + 20, 280)
                items.append((rider_fig(0.4), (x, lerp(GROUND - 100 * S, GROUND - 22 * S, e)), lerp(18, 96, e), 1, S))
                sxp = x0 + 470 + 260 * e
                bounce = abs(math.sin(q * 9)) * 90 * (1 - q)
                items.append((scooter_fig(0), (sxp, GROUND - 10 * S - bounce), lerp(0, 160 + 200 * (k % 2), e), 1, S))
                shake = max(0, 1 - q / 0.25) * 34
                flash = max(0, 1 - q / 0.1) * 0.7
            zoom, cy = 1.15, 1250
            cx = 560
        elif t < t_quit:  # ---------------- natáčí mě, POZÉR
            p = clamp01((t - t_poser) / 1.3)
            x = 620
            shadow(wd, x + 20, lerp(280, 150, p))
            items.append((rider_fig(lerp(0.9, 0.15, p)), (x, lerp(GROUND - 22 * S, GROUND - 100 * S, ease_io(p))), lerp(96, 0, ease_io(p)), 1, S))
            items.append((scooter_fig(0), (x + 220, GROUND - 10 * S), 160, 1, S))
            zoom = lerp(1.1, 1.25, (t - t_poser) / (t_quit - t_poser))
            cx, cy = 600, 1250
            if t >= EVENTS["stamp"]:
                q = (t - EVENTS["stamp"]) / 0.18
                shake = max(0, 1 - (t - EVENTS["stamp"]) / 0.3) * 40
                tint = (RED, 0.25 * max(0, 1 - (t - EVENTS["stamp"]) / 0.6))
        elif t < t_guy:  # ---------------- chtěl jsem to zabalit
            p = (t - t_quit) / (t_guy - t_quit)
            x = lerp(640, 380, p)
            ph = (t - t_quit) * 7
            shadow(wd, x)
            items.append((walker_fig(ph, hand_bar=True), (x, GROUND - 100 * S), 0, -1, S))
            items.append((scooter_fig(0), (x - 75 * S, GROUND - 100 * S), 0, -1, S))
            sat = lerp(0.6, 0.05, ease_io(p))
            zoom = lerp(1.25, 1.05, ease_io(p))
            cx, cy = 520, 1150
            dark = 0.25 * p
            glow_amt = 1 - 0.8 * p
        elif t < t_ride:  # ---------------- týpek si přisedne
            p = (t - t_guy) / (t_ride - t_guy)
            seat_y = GROUND - 100
            items.append((sitter_fig(sad=1.0 - 0.8 * ease_io((t - (t_ride - 1.2)) / 0.8), look=0), (190, seat_y), 0, 1, S))
            items.append((scooter_fig(0), (560, GROUND - 100 * S), -24, -1, S * 0.95))
            walk_end = t_guy + 1.4
            if t < walk_end:
                q = (t - t_guy) / 1.4
                gx = lerp(1000, 370, ease_out(q))
                shadow(wd, gx)
                items.append((walker_fig((t - t_guy) * 8, cap_back=True), (gx, GROUND - 100 * S), 0, -1, S * 1.04))
            else:
                items.append((sitter_fig(sad=0.15, cap_back=True, look=ease_io((t - walk_end) / 0.5)), (350, seat_y), 0, 1, S * 1.04))
            sat = lerp(0.1, 1.0, ease_io((t - walk_end) / 5.5))
            zoom = lerp(1.15, 1.45, ease_io(p))
            cx, cy = 300, lerp(1200, 1260, p)
            glow_amt = lerp(0.2, 1.0, ease_io((t - walk_end) / 5.5))
            dark = 0.25 * (1 - ease_io((t - walk_end) / 3))
        elif t < t_now:  # ---------------- TEN DEN JSEM TO DAL
            sat = 1.25
            if t < t_jump:
                q = (t - t_ride) / (t_jump - t_ride)
                x = lerp(-80, 300, q)
                shadow(wd, x)
                items.append((rider_fig(0.3), (x, GROUND - 100 * S), 0, 1, S))
                items.append((scooter_fig(0), (x, GROUND - 100 * S), 0, 1, S))
                zoom, cx, cy = 1.05, 540, 1200
            elif t < t_land:
                q = (t - t_jump) / (t_land - t_jump)
                x = lerp(300, 640, q)
                hgt = 420 * math.sin(math.pi * q)
                shadow(wd, x, 140 - hgt * 0.2)
                pv = (x, GROUND - 100 * S - hgt)
                items.append((scooter_fig(ease_io(q) * 2 * math.pi), pv, 0, 1, S))
                items.append((rider_fig(0.55, lift=45 * math.sin(math.pi * q)), pv, -6 * math.sin(math.pi * q), 1, S))
                zoom, cx, cy = lerp(1.05, 1.3, q), lerp(540, 600, q), lerp(1200, 1150, q)
            else:
                q = (t - t_land)
                x = 640 + 160 * q
                shadow(wd, x)
                items.append((rider_fig(lerp(0.6, 0.2, ease_out(q / 0.3)), arms_up=ease_out((q - 0.3) / 0.4)), (x, GROUND - 100 * S), 0, 1, S))
                items.append((scooter_fig(0), (x, GROUND - 100 * S), 0, 1, S))
                zoom, cx, cy = lerp(1.3, 1.1, ease_out(q / 1.5)), 640 + 80 * q, 1180
                shake = max(0, 1 - q / 0.4) * 45
                flash = max(0, 1 - q / 0.22)
        else:  # ---------------- brand + CTA
            q = t - t_now
            x = lerp(-60, 1140, q / (total - t_now + 0.5))
            shadow(wd, x)
            items.append((rider_fig(0.2), (x, GROUND - 100 * S), 0, 1, S))
            items.append((scooter_fig(0), (x, GROUND - 100 * S), 0, 1, S))
            zoom, cx, cy = lerp(1.0, 1.08, q / 6), 540, 1100
            dark = 0.55
            flash = max(0, 1 - q / 0.1) * 0.6

        draw_with_glow(world, items, glow_amt=glow_amt)

        # kamera
        if shake:
            cx += random.uniform(-shake, shake)
            cy += random.uniform(-shake, shake)
        cw, chh = W / zoom, H / zoom
        cx = min(max(cx, cw / 2), W - cw / 2)
        cy = min(max(cy, chh / 2), H - chh / 2)
        frame = world.crop((int(cx - cw / 2), int(cy - chh / 2), int(cx + cw / 2), int(cy + chh / 2))).resize((W, H), Image.BILINEAR)

        # barvy
        a = np.asarray(frame).astype(np.float32)
        if sat != 1.0:
            gray = a.mean(2, keepdims=True)
            a = gray + (a - gray) * sat
        if tint:
            col, amt = tint
            a = a * (1 - amt) + np.array(col, np.float32) * amt * (a.mean(2, keepdims=True) / 255 * 1.4)
        a = a * vig
        if dark:
            a *= (1 - dark)
        g = grains[fi % len(grains)]
        g = np.repeat(np.repeat(g, 2, 0), 2, 1)[:, :, None]
        a += g * 5
        frame = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

        ov = frame
        # --- overlaye
        if t < t_fall:
            for h, im in zip(hahas, haha_imgs):
                if t >= h["t"]:
                    q = t - h["t"]
                    sc = 1 + 0.6 * (1 - ease_out(q / 0.15))
                    al = clamp01(1 - (q - 1.1) / 0.3)
                    if al > 0:
                        paste_center(ov, im, h["x"], h["y"] - 30 * q, scale=sc, rot=h["rot"], alpha=al)
        if t_fall <= t < t_poser:
            k = sum(1 for c in EVENTS["crashes"] if t >= c)
            num = 47 + k
            q = t - (EVENTS["crashes"][k - 1] if k else t_fall)
            im = text_img(f"PÁD #{num}", 96, fill=RED if k else WHITE, stroke=9)
            paste_center(ov, im, W / 2, 300, scale=1 + 0.35 * (1 - ease_out(q / 0.15)) if k else 1)
        if t_poser <= t < t_quit:
            for i, (px, py, pr) in enumerate([(120, 1700, 14), (380, 1790, 4), (960, 1690, -14)]):
                bob = math.sin(t * 3 + i * 2) * 10
                rise = 300 * (1 - ease_out((t - t_poser - i * 0.15) / 0.4))
                paste_center(ov, phone, px, py + bob + rise, rot=pr)
            if t >= EVENTS["stamp"]:
                q = (t - EVENTS["stamp"]) / 0.14
                paste_center(ov, stamp_box, W / 2, 900, scale=lerp(2.6, 1.0, ease_out(q)), rot=-9, alpha=clamp01(q * 3))
        if t_land <= t < t_now:
            q = t - t_land
            d = ImageDraw.Draw(ov)
            lx, ly = 640 + 160 * 0, GROUND
            zx = (lx - cx) * zoom + W / 2
            zy = (ly - cy) * zoom + H / 2
            for vx, vy, life in sparks:
                if q < life:
                    px = zx + vx * q
                    py = zy + vy * q + 1600 * q * q
                    d.line((px, py, px - vx * 0.03, py - (vy + 3200 * q) * 0.03), fill=(255, 200 + int(55 * (1 - q / life)), 80), width=6)
            if q > 0.15:
                paste_center(ov, tw_stamp, W / 2, 1000, scale=lerp(1.8, 1, ease_out((q - 0.15) / 0.15)), rot=6, alpha=clamp01((q - 0.15) * 6))
        if t >= t_now:
            q = t - t_now
            # logo
            paste_center(ov, logo_glow, W / 2, 860, alpha=0.9 * clamp01(q / 0.3) * (0.8 + 0.2 * math.sin(t * 5)))
            paste_center(ov, logo, W / 2, 860, scale=1 + 0.25 * (1 - ease_out(q / 0.25)), alpha=clamp01(q / 0.12))
            if q > 0.35:
                paste_center(ov, sub, W / 2, 1010, alpha=clamp01((q - 0.35) / 0.3))
            napis = [w for w in L["now"]["words"] if w["w"].upper().startswith("NAPIŠ")][0]["s"]
            if t >= napis - 0.05:
                r = t - napis + 0.05
                pulse = 1 + 0.04 * math.sin(r * 9) + 0.3 * (1 - ease_out(r / 0.2))
                bw, bh = cta_txt.width + 90, cta_txt.height + 70
                box = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
                bd = ImageDraw.Draw(box)
                bd.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=34, fill=YELLOW)
                box.alpha_composite(cta_txt, (45, 35))
                paste_center(ov, box, W / 2, 560, scale=pulse)
        draw_captions(ov, t, chunks, cy=560 if t < t_now else 420)
        if flash > 0:
            ov = Image.blend(ov, Image.new("RGBA", (W, H), (255, 255, 255, 255)), min(1, flash))
        out = ov.convert("RGB")
        if stills:
            out.save(stills_dir_path(fi))
        else:
            ff.stdin.write(out.tobytes())
    if ff:
        ff.stdin.close()
        ff.wait()


STILLS_DIR = None


def stills_dir_path(fi):
    return os.path.join(STILLS_DIR, f"f{fi:04d}.jpg")


def main():
    global STILLS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--vo-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "deswinzs_pribeh.mp4"))
    ap.add_argument("--stills", help="složka: vyrenderuje jen kontrolní snímky")
    ap.add_argument("--times", default="0.3,2,4.5,5.6,8,10.5,12,14,18,20.7,21.6,22.3,24,27,29")
    a = ap.parse_args()
    L, lines, total = build_timeline(a.vo_dir)
    compute_events(L)
    print(f"délka: {total:.2f}s")
    for l in lines:
        print(f"  {l['id']:6s} {l['start']:6.2f} – {l['end']:6.2f}")
    if a.stills:
        STILLS_DIR = a.stills
        os.makedirs(a.stills, exist_ok=True)
        render(L, lines, total, None, None, stills=[int(float(x) * FPS) for x in a.times.split(",")])
        return
    wav = os.path.splitext(a.out)[0] + "_audio.wav"
    synth_audio(L, lines, total, wav)
    render(L, lines, total, a.out, wav)
    os.remove(wav)
    print("hotovo:", a.out)


if __name__ == "__main__":
    main()
