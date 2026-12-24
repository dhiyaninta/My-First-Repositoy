import math
import os
import subprocess
import sys
import time

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

rng = np.random.default_rng(7)
TAU = 2 * math.pi

# Setting setting dulu MInta MAAF almk mn than loh yak
TEKS = "Sorry :("
JUMLAH_TEKS = 3
SEL = 4                
GW, GH = 144, 180          #bag pixel datar n tgk
W, H = GW * SEL, GH * SEL
FPS = 120
DURASI = 16                  
SKALA = 120                   
JARAK_KAMERA = 30.0
CAHAYA = np.array([-0.5, 0.55, 0.67])
CAHAYA /= np.linalg.norm(CAHAYA)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def halus(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def campur(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# gae model 3D
class Model:
    def __init__(self):
        self.data = []                       

    def tambah(self, P, N, C, muncul):
        C = np.broadcast_to(C, P.shape).reshape(-1, 3)
        P = P.reshape(-1, 3)
        N = N.reshape(-1, 3)
        T = muncul + rng.random(len(P)) * 0.9
        self.data.append((P, N, C, T))

    def permukaan(self, P, C, muncul):
        """P berbentuk grid (i, j, 3); normal dihitung dari grid."""
        N = unit(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        self.tambah(P, N, C, muncul)

    def jadi(self):
        return [np.concatenate(x).astype(np.float32) for x in zip(*self.data)]


def kurva(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def tabung(m, jalur, radius, warna, muncul, sisi=10):
    arah = unit(np.gradient(jalur, axis=0))
    a = unit(np.cross(arah, np.array([0.0, 0.0, 1.0])))
    b = np.cross(arah, a)
    sudut = np.linspace(0, TAU, sisi, endpoint=False)
    N = a[:, None] * np.cos(sudut)[None, :, None] + b[:, None] * np.sin(sudut)[None, :, None]
    m.tambah(jalur[:, None] + radius * N, N, warna, muncul)


def tulip(m, pangkal, sumbu, ukuran, nada, muncul):
    """Kepala tulip: 6 kelopak melengkung membentuk cawan."""
    w = unit(sumbu)
    a = unit(np.cross(w, np.array([0.0, 0.0, 1.0])))
    b = np.cross(w, a)
    s = np.linspace(0, 1, 56)[:, None]
    u = np.linspace(-1, 1, 36)[None, :]
    lebar = np.sin(math.pi * (0.15 + 0.62 * s)) ** 0.65 * np.clip(1 - s ** 6, 0, 1) ** 0.55
    profil = np.interp(s, [0, 0.14, 0.42, 0.75, 1], [0.04, 0.23, 0.31, 0.28, 0.13])
    putar = rng.uniform(0, TAU)

    for k in range(6):
        luar = k % 2 == 0
        sudut = TAU * k / 6 + putar + math.radians(58) * lebar * u
        r = profil * (1.06 if luar else 0.90) + 0.022 * u * s - 0.02 * u ** 2
        tinggi = 0.68 * s * (rng.uniform(0.94, 1.08) if luar else 1.06)
        tinggi = tinggi * np.ones_like(u)
        x, z = r * np.cos(sudut), r * np.sin(sudut)
        P = pangkal + ukuran * (x[..., None] * a + tinggi[..., None] * w + z[..., None] * b)

        S = s * np.ones_like(u)
        api = halus(0.95, 0.35, np.abs(u)) * np.ones_like(S)
        C = campur(rgb("#f6b9bd"), nada, 0.25 + 0.75 * api)
        C = campur(C, rgb("#b01d45"), 0.55 * np.exp(-(u / 0.45) ** 2) * halus(0.95, 0.35, S))
        urat = (0.5 + 0.5 * np.cos(u * 14 + 5 * S)) ** 3
        C = campur(C, rgb("#c23a5c"), 0.30 * urat)
        C = campur(C, rgb("#f4e3c8"), 0.85 * halus(0.24, 0.02, S))
        C = campur(C, rgb("#ffe3e4"), 0.42 * halus(0.82, 1.0, np.abs(u)) * np.ones_like(S))
        C = C * (1.0 if luar else 0.78)
        m.permukaan(P, C, muncul)


def daun(m, p0, p1, p2, lebar, muncul):
    g = kurva(p0, p1, p2, 190)
    arah = unit(np.gradient(g, axis=0))
    samping = unit(np.cross(arah, np.array([0.0, 0.0, 1.0])))
    depan = np.cross(samping, arah)
    t = np.linspace(0, 1, len(g))[:, None, None]
    u = np.linspace(-1, 1, 20)[None, :, None]
    lb = lebar * np.sin(math.pi * np.clip(0.1 + 0.9 * t, 0, 1)) ** 0.8
    P = g[:, None] + samping[:, None] * lb * u + depan[:, None] * lb * 0.55 * u ** 2
    C = campur(rgb("#2c5226"), rgb("#6d9640"), (t * np.ones_like(u))[..., 0])
    C = C * (1 - 0.25 * u ** 2)
    C = campur(C, rgb("#a9bd6c"), np.exp(-(u[..., 0] / 0.1) ** 2) * np.ones(P.shape[:2]))
    m.permukaan(P, C, muncul)


def kertas(m, skala, naik, warna, muncul):
    """Corong kertas: tinggi di belakang, berbentuk V di depan."""
    th = np.linspace(-math.pi, math.pi, 420)[None, :]        # 0 = depan
    s = np.linspace(0, 1, 170)[:, None]
    atas = 0.92 + 1.38 * halus(0.05, 1.9, np.abs(th)) + naik
    atas = atas + 0.16 * np.exp(-((np.abs(th) - 1.75) / 0.3) ** 2)
    y = s * atas
    r = (0.24 + 0.80 * (y / 1.7) ** 0.9) * skala
    r = r * (1 + 0.05 * np.sin(th * 9 + 2 * s) * s + 0.02 * np.sin(th * 23))
    P = np.stack([r * np.sin(th) * 1.12, y, r * np.cos(th) * 0.82], axis=-1)
    serat = 1 + 0.09 * np.sin(th * 31 + 3 * s) + 0.10 * rng.random(y.shape)
    C = warna * (serat * (0.72 + 0.28 * s))[..., None]
    C = campur(C, rgb("#f7deb2"), halus(0.955, 0.99, s * np.ones_like(th)))
    m.permukaan(P, C, muncul)


def rok(m, muncul):
    """Bagian bawah kertas di bawah ikatan."""
    th = np.linspace(-math.pi, math.pi, 320)[None, :]
    s = np.linspace(0, 1, 90)[:, None]
    r = 0.24 + 0.34 * np.sin(math.pi * 0.62 * s)
    r = r * (1 + 0.09 * np.sin(th * 8) * s)
    y = -0.95 * s * np.ones_like(th)
    P = np.stack([r * np.sin(th) * 1.05, y, r * np.cos(th) * 0.85], axis=-1)
    C = rgb("#c29a68") * ((1 + 0.12 * np.sin(th * 8)) * (1 - 0.18 * s)
                          + 0.08 * rng.random(y.shape))[..., None]
    m.permukaan(P, C, muncul)


def pita(m, titik, lebar, muncul):
    """Pita satin mengikuti kurva bezier kubik."""
    t = np.linspace(0, 1, 170)[:, None]
    p0, p1, p2, p3 = (np.array(p, float) for p in titik)
    g = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
    arah = unit(np.gradient(g, axis=0))
    samping = unit(np.cross(arah, np.array([0.0, 0.0, 1.0])))
    u = np.linspace(-1, 1, 18)[None, :, None]
    P = g[:, None] + samping[:, None] * lebar * u
    P[..., 2] += 0.03 * (1 - u[..., 0] ** 2)
    C = rgb("#23156a") * (0.92 + 0.22 * np.sin(t * 7 + 0.6))[:, :, None]
    C = campur(C * np.ones_like(P), rgb("#230aa0"),
               np.exp(-((u[..., 0] + 0.35) / 0.25) ** 2) * np.ones(P.shape[:2]) * 0.6)
    m.permukaan(P, C, muncul)


def buat_buket():
    m = Model()
    kertas(m, 1.00, 0.00, rgb("#c9a270"), 0.0)
    kertas(m, 1.09, -0.14, rgb("#b08a5d"), 0.3)
    rok(m, 0.2)

    ikat = np.array([0.0, 0.05, 0.0])
    # (x, y, z) pangkal tiap bunga
    bunga = [(-0.62, 2.35, -0.45), (0.00, 2.52, -0.55), (0.63, 2.34, -0.42),
             (-1.02, 1.97, -0.10), (-0.34, 2.18, -0.10), (0.34, 2.20, -0.08), (1.03, 1.95, -0.08),
             (-0.72, 1.74, 0.30), (0.00, 1.92, 0.30), (0.72, 1.72, 0.30),
             (-0.37, 1.45, 0.60), (0.38, 1.43, 0.60)]
    nada = [rgb("#2c18dc"), rgb("#3c68d1"), rgb("#606eec")]
    for i, pos in enumerate(bunga):
        ujung = np.array(pos)
        tengah = np.array([ujung[0] * 0.3, ujung[1] * 0.55, ujung[2] * 0.4])
        tabung(m, kurva(ikat, tengah, ujung, 150), 0.038, rgb("#5c8736"), 1.0 + i * 0.05)
        sumbu = unit(ujung - tengah) * 0.6 + np.array([0, 0.7, 0.12])
        tulip(m, ujung, sumbu, 1.04, nada[i % 3], 2.0 + i * 0.13)

    for i in range(13):
        x = -1.15 + 2.3 * i / 12 + rng.uniform(-0.08, 0.08)
        ujung = np.array([x, rng.uniform(1.75, 2.45), rng.uniform(-0.35, 0.45)])
        daun(m, ikat + [x * 0.12, 0.1, 0], np.array([x * 0.4, 1.35, ujung[2]]), ujung,
             rng.uniform(0.07, 0.12), 1.3 + i * 0.04)

    # bunga kecil pengisi
    for i in range(46):
        sdt = rng.uniform(0, TAU)
        rad = math.sqrt(rng.random())
        c = np.array([1.28 * rad * math.cos(sdt), 2.35 - 0.6 * rad ** 2 + rng.uniform(-0.15, 0.4),
                      0.65 * rad * math.sin(sdt)])
        tabung(m, kurva(ikat, c * [0.3, 0.6, 0.3], c, 100), 0.011, rgb("#4c6722"), 1.6, 6)
        for _ in range(7):
            pusat = c + rng.normal(0, 0.055, 3)
            n = unit(rng.normal(0, 1, (26, 3)))
            warna = rgb("#f3ead0") if rng.random() < 0.75 else rgb("#897e58")
            m.tambah(pusat + 0.026 * n, n, warna, 3.2 + i * 0.015)

    # pita di leher buket
    z = 0.33
    pita(m, [(0, .08, z), (-.55, .55, z + .12), (-.85, -.12, z + .12), (-.04, .02, z)], .085, 4.0)
    pita(m, [(0, .08, z), (.55, .55, z + .12), (.85, -.12, z + .12), (.04, .02, z)], .085, 4.0)
    pita(m, [(-.03, .02, z + .03), (-.15, -.3, z + .35), (-.3, -.55, z + .35), (-.55, -.92, z + .2)],
         .08, 4.3)
    pita(m, [(.03, .02, z + .03), (.2, -.28, z + .35), (.25, -.6, z + .35), (.58, -.85, z + .2)],
         .08, 4.3)
    n = unit(rng.normal(0, 1, (900, 3)))
    m.tambah(np.array([0, .05, z + .07]) + n * [0.11, 0.09, 0.08], n, rgb("#0b0236"), 4.2)
    return m.jadi()


# bag tulisan nama MBG  gweeeeee
def titik_teks():
    kandidat = [
        "C:/Windows/Fonts/segoescb.ttf",
        "C:/Windows/Fonts/segoesc.ttf",
        "/System/Library/Fonts/Supplemental/SnellRoundhand.ttc",
        "/usr/share/fonts/truetype/google-fonts/GreatVibes-Regular.ttf",
        os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSerif-BoldItalic.ttf"),
    ]
    path = next(p for p in kandidat if os.path.exists(p))
    font = ImageFont.truetype(path, 100)
    x0, y0, x1, y1 = font.getbbox(TEKS)
    img = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), TEKS, font=font, fill=255)
    lebar = 60                                     
    tinggi = max(1, round(img.height * lebar / img.width))
    kecil = np.asarray(img.resize((lebar, tinggi), Image.LANCZOS))
    yy, xx = np.nonzero(kecil > 105)
    return xx - lebar / 2, yy - tinggi / 2


# latar & pixel berlian e
def buat_latar():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    jarak = np.hypot((xx - W / 2) / W, (yy - H * 0.45) / H)
    c = campur(rgb("#2a1a0e"), rgb("#050303"), halus(0.05, 0.62, jarak))
    sudut = np.arctan2(yy + 140, xx + 120)
    for pusat, lebar, kuat in [(0.62, 0.05, 30), (0.82, 0.035, 22), (1.02, 0.06, 16)]:
        sinar = np.exp(-((sudut - pusat) / lebar) ** 2) * np.exp(-np.hypot(xx, yy) / 620)
        c += sinar[..., None] * kuat * np.array([1.5, 1.05, 0.6])
    return np.clip(c, 0, 255).astype(np.float32)


def bentuk_berlian():
    """Satu manik: terang di kiri atas, gelap di tepi."""
    yy, xx = (np.mgrid[0:SEL, 0:SEL] - (SEL - 1) / 2) / (SEL / 2)
    d = np.maximum(np.abs(xx), np.abs(yy))
    t = 1.08 - 0.22 * (xx + yy) - 0.38 * halus(0.55, 0.85, d)
    t[1, 1] += 0.22
    return t.astype(np.float32)


print("Menyusun berlian...")
P, N, C, T = buat_buket()
TX, TY = titik_teks()
LATAR = buat_latar()
UBIN = np.tile(bentuk_berlian(), (GH, GW))[..., None]

# posisi awal: serpihan turun berputar dari atas lalu menyatu
_, kel = np.unique(np.floor(P / 0.11).astype(np.int32), axis=0, return_inverse=True)
kel = kel.reshape(-1)
_n = kel.max() + 1
_wakil = np.zeros(_n, np.int64)
_wakil[kel] = np.arange(len(P))
T = T[_wakil][kel]
GESER = np.stack([rng.uniform(-0.9, 0.9, _n), rng.uniform(1.2, 3.2, _n),
                  rng.uniform(-0.9, 0.9, _n)], axis=1).astype(np.float32)[kel]

JATUH = rng.random((75, 5))               # x, fase, kecepatan, ukuran, goyang
BINTANG = rng.random((60, 3))


# bag render
def proyeksi(Q):
    pers = JARAK_KAMERA / (JARAK_KAMERA - Q[:, 2])
    gx = ((W / 2 + Q[:, 0] * SKALA * pers) / SEL).astype(np.int32)
    gy = ((H * 0.56 - (Q[:, 1] - 1.0) * SKALA * pers) / SEL).astype(np.int32)
    return gx, gy


def putar(V, yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return V @ (Rx @ R).T.astype(np.float32)


def render(t):
    yaw = 0.55 * math.sin(TAU * t / 9)
    pitch = 0.22
    Q = P
    # serpihan turun lalu menyatu; kertas dulu, kemudian batang, bunga, pita
    sisa = np.clip(1 - (t - T) / 1.1, 0, 1)
    if sisa.any():
        e = sisa ** 2
        Q = P + GESER * e[:, None]
        sudut = 3.0 * e
        x, z = Q[:, 0].copy(), Q[:, 2].copy()
        Q[:, 0] = x * np.cos(sudut) - z * np.sin(sudut)
        Q[:, 2] = x * np.sin(sudut) + z * np.cos(sudut)
    tampak = t > T - 0.15
    Q = putar(Q[tampak], yaw, pitch)
    n = putar(N[tampak], yaw, pitch)
    n = np.where(n[:, 2:3] < 0, -n, n)                    # normal menghadap kamera
    d = n @ CAHAYA.astype(np.float32)
    kilap = np.clip(n @ unit(CAHAYA + [0, 0, 1]).astype(np.float32), 0, 1) ** 18
    terang = 0.42 + 0.68 * np.clip(d, 0, 1) + 0.12 * np.clip(Q[:, 2], -1, 1)
    warna = C[tampak] * terang[:, None] + 30 * kilap[:, None]

    # tulisan MBG gwAAAA mengelilingi buket
    teks_q, teks_w = [], []
    for k in range(JUMLAH_TEKS):
        a = TAU * (t / 12 + k / JUMLAH_TEKS)
        pusat = np.array([[1.62 * math.sin(a), 0.78 + 0.12 * math.cos(a * 2), 1.45 * math.cos(a)]])
        pusat = putar(pusat.astype(np.float32), 0, pitch)[0]
        # huruf ditempatkan pas di kisi berlian supaya tidak bolong
        pers = JARAK_KAMERA / (JARAK_KAMERA - pusat[2])
        kx = round(float(W / 2 + pusat[0] * SKALA * pers) / SEL)
        ky = round(float(H * 0.56 - (pusat[1] - 1.0) * SKALA * pers) / SEL)
        q = np.stack([((kx + np.floor(TX) + 0.5) * SEL - W / 2) / (SKALA * pers),
                      1.0 - ((ky + np.floor(TY) + 0.5) * SEL - H * 0.56) / (SKALA * pers),
                      np.full(len(TX), pusat[2])], axis=1)
        emas = campur(rgb("#fff3cf"), rgb("#e79a62"), halus(-7, 7, TY))
        redup = 0.62 + 0.38 * halus(-1.4, 1.4, pusat[2])
        muncul = halus(4.2, 5.4, t)
        if muncul > 0:
            teks_q.append(q.astype(np.float32))
            teks_w.append((emas * redup * muncul).astype(np.float32))
    n_buket = len(Q)
    if teks_q:
        Q = np.concatenate([Q] + teks_q)
        warna = np.concatenate([warna] + teks_w)

    gx, gy = proyeksi(Q)
    ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH)
    urut = np.flatnonzero(ok)
    urut = urut[np.argsort(Q[urut, 2])]                   # jauh dulu, dekat menimpa
    grid = np.zeros((GH, GW, 3), np.float32)
    isi = np.zeros((GH, GW), bool)
    grid[gy[urut], gx[urut]] = warna[urut]
    isi[gy[urut], gx[urut]] = True

    # garis gelap di sekeliling huruf supaya terbaca
    if len(Q) > n_buket:
        huruf = np.zeros_like(isi)
        menang = np.full((GH, GW), -1)
        menang[gy[urut], gx[urut]] = urut
        huruf = menang >= n_buket
        tepi = huruf.copy()
        for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)]:
            tepi |= np.roll(huruf, (dy, dx), (0, 1))
        tepi &= ~huruf
        grid[tepi] *= 0.35

    # kelopak jatuh (kotak kecil)
    for x, fase, v, uk, goyang in JATUH:
        yy = int(((fase + t * (0.035 + 0.06 * v)) % 1.0) * (GH + 8)) - 4
        xx = int(x * GW + 5 * math.sin(t * (0.6 + goyang) + fase * TAU))
        balik = math.sin(t * (2 + 3 * goyang) + x * 9)
        lb = 2 + int(uk > 0.55) + int(uk > 0.85)
        tg = 1 + int(abs(balik) > 0.45) + int(uk > 0.85)
        if 0 <= xx < GW - lb and 0 <= yy < GH - tg:
            c = rgb("#e8827f") * (0.55 + 0.45 * uk) * (1.0 if balik > 0 else 0.75)
            grid[yy:yy + tg, xx:xx + lb] = c
            isi[yy:yy + tg, xx:xx + lb] = True

    besar = np.repeat(np.repeat(grid, SEL, 0), SEL, 1) * UBIN
    mask = np.repeat(np.repeat(isi, SEL, 0), SEL, 1)
    hasil = np.where(mask[..., None], besar, LATAR)

    for x, y, f in BINTANG:
        nyala = max(0.0, math.sin(t * 2.2 + f * TAU)) ** 4
        px, py = int(3 + x * (W - 6)), int(3 + y * (H - 6))
        if nyala > 0.05 and not mask[py, px]:
            for sl in (np.s_[py, px - 2:px + 3], np.s_[py - 2:py + 3, px]):
                hasil[sl] += nyala * np.array([200, 170, 130])
    return np.clip(hasil, 0, 255).astype(np.uint8)


def main():
    if "--mp4" in sys.argv:
        pipa = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
             "-pix_fmt", "yuv420p", "tulip_diamond.mp4"], stdin=subprocess.PIPE)
        for i in range(DURASI * FPS):
            pipa.stdin.write(render(i / FPS).tobytes())
        pipa.stdin.close()
        pipa.wait()
        return

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#050303")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    layar = ax.imshow(render(0), interpolation="antialiased")
    mulai = time.perf_counter()

    def animasi(_):
        layar.set_data(render(time.perf_counter() - mulai))
        return (layar,)

    fig.ani = FuncAnimation(fig, animasi, interval=1000 / FPS, blit=True,
                            cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
