"""Ek-5 olculerine gore sentetik Turk tescil plakasi ureticisi.
Kaynak: Araclarin Satis, Devir ve Tescil Hizmetlerinin Yurutulmesi Hakkinda Yonetmelik
(RG 31.01.2018/30318; son degisiklik RG 09.04.2026/33219), md.33, Ek-5/A-F, Ek-5/M.
Uretilen her plaka icin dogru cevap (ground truth) da dondurulur.
Ucretsiz kutuphaneler: numpy, opencv, pyyaml.
"""
import cv2, numpy as np, yaml, random
from pathlib import Path

PX = 4  # mm basina piksel (cizim cozunurlugu)
HARFLER = list('ABCDEFGHIJKLMNOPRSTUVYZ')   # Ek-5: Q, W, X ve Turkce harf yok
RAKAMLAR = list('0123456789')
TR_MAVI_BGR = (153, 51, 0)                  # yaklasik AB mavisi (Ek-7 bandinin icinde)

class Uretici:
    def __init__(self, templates_dir):
        d = Path(templates_dir)
        self.fmt = yaml.safe_load(open(d / 'plaka_formatlari.yaml', encoding='utf-8'))
        self.glif = {}
        for p in (d / 'sablon').glob('*.png'):
            g = cv2.imread(str(p), 0)
            self.glif[p.stem] = (g < 128).astype(np.uint8)
        # Ek-5 harf cizimi yatayda olcekli degil -> 'H' genisligi 36 mm kabul edilir
        h = self.glif['H']; self.sx = 36.0 / (h.shape[1] / h.shape[0] * 77.0)

    def _glif_mm(self, ch, yuk_mm=77.0):
        key = ch if ch != '4' else '4a'
        g = self.glif[key]
        w_mm = g.shape[1] / g.shape[0] * 77.0 * self.sx
        return g, min(w_mm, 36.0) * yuk_mm / 77.0  # kutu genisligini (36 mm) asamaz

    def metin_uret(self, ek):
        grp = self.fmt['formatlar'][ek]['gruplar']
        il = f"{random.randint(1, 81):02d}"
        harf = ''.join(random.choice(HARFLER) for _ in range(grp[1]))
        rak = ''.join(random.choice(RAKAMLAR) for _ in range(grp[2]))
        if rak[0] == '0': rak = '1' + rak[1:]
        return [il, harf, rak]

    def ciz(self, ek=None, metin=None, kusur=None):
        """Duz (ust gorunus) plaka cizer. kusur sozlugu:
        yukseklik_carpani, kalinlik_mm (+kalin/-ince), aralik_kaydirma_mm (2. grup),
        karartma (0-1), tr_yok (bool), farkli_font (bool)"""
        kusur = kusur or {}
        ek = ek or random.choice(list(self.fmt['formatlar']))
        f = self.fmt['formatlar'][ek]
        metin = metin or self.metin_uret(ek)
        W, H = 520 * PX, 110 * PX
        img = np.full((H, W, 3), 245, np.uint8)
        # bordur (md.33: 5 mm) - siyah ince cerceve
        cv2.rectangle(img, (int(2*PX), int(2*PX)), (W-int(2*PX), H-int(2*PX)), (20,20,20), int(1.5*PX))
        gt = dict(ek=ek, metin=' '.join(metin), kusur=kusur, karakterler=[])
        # TR seridi (Ek-5/M): 40 x 100 mm, TR yazisi 30 x 20 mm, alttan 20 mm
        if not kusur.get('tr_yok'):
            x0, y0 = 6*PX, 5*PX
            cv2.rectangle(img, (x0, y0), (x0+40*PX, y0+100*PX), TR_MAVI_BGR, -1)
            for i, ch in enumerate('TR'):
                g, _ = self._glif_mm(ch)
                gw, gh = 14*PX, 20*PX
                gg = cv2.resize(g, (gw, gh), interpolation=cv2.INTER_AREA)
                gx = x0 + 5*PX + i*16*PX; gy = y0 + 60*PX
                img[gy:gy+gh, gx:gx+gw][gg > 0] = (255, 255, 255)
            gt['tr_seridi_mm'] = [6, 5, 46, 105]
        yc = kusur.get('yukseklik_carpani', 1.0)
        yuk = 77.0 * yc
        kay = kusur.get('aralik_kaydirma_mm', 0.0)
        chars = ''.join(metin)
        kutular = f['karakter_kutulari_x_mm']
        n1 = len(metin[0])
        for i, (ch, (bx0, bx1)) in enumerate(zip(chars, kutular)):
            if i >= n1 and i < n1 + len(metin[1]): bx0 += kay; bx1 += kay
            if kusur.get('farkli_font'):
                gw_mm = 36.0 if ch not in '1I' else 14.0
                g = self._font_glif(ch, gw_mm, yuk)
            else:
                g, gw_mm = self._glif_mm(ch, yuk)
            cx = (bx0 + bx1) / 2.0
            x0 = int(round((cx - gw_mm/2) * PX)); x1 = int(round((cx + gw_mm/2) * PX))
            yc0 = 55.0 - yuk/2; y0 = int(round(yc0 * PX)); y1 = int(round((yc0 + yuk) * PX))
            gg = cv2.resize(g, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
            t = kusur.get('kalinlik_mm', 0.0)
            if t:
                k = max(1, int(round(abs(t) * PX)))
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
                big = cv2.copyMakeBorder(gg, k+1, k+1, k+1, k+1, cv2.BORDER_CONSTANT, 0)
                big = cv2.dilate(big, ker) if t > 0 else cv2.erode(big, ker)
                ys, xs = slice(y0-k-1, y1+k+1), slice(x0-k-1, x1+k+1)
                img[ys, xs][big > 0] = (15, 15, 15)
            else:
                img[y0:y1, x0:x1][gg > 0] = (15, 15, 15)
            gt['karakterler'].append(dict(ch=ch, kutu_mm=[x0/PX, y0/PX, x1/PX, y1/PX]))
        k = kusur.get('karartma', 0.0)
        if k:  # film/karartma: tum plaka koyulasir, kontrast duser
            img = (img.astype(np.float32) * (1 - k) + 40 * k).astype(np.uint8)
        return img, gt

    def _font_glif(self, ch, w_mm, h_mm):
        # Standart disi yazi tipi: OpenCV'nin yerlesik Hershey fontu
        c = np.zeros((200, 160), np.uint8)
        cv2.putText(c, ch, (5, 185), cv2.FONT_HERSHEY_TRIPLEX, 7, 1, 14, cv2.LINE_AA)
        ys, xs = np.where(c > 0)
        return c[ys.min():ys.max()+1, xs.min():xs.max()+1]

def bozunum(img, gt, hedef_gen_px=200, rng=None, aci=0.06, bulanik=1.0, gurultu=4, jpeg=80):
    """Gercekci kamera kosullari: perspektif, kucultme, bulaniklik, gurultu, JPEG.
    Donen gt'ye goruntu uzerindeki plaka koseleri eklenir."""
    rng = rng or np.random.default_rng()
    H, W = img.shape[:2]
    s = hedef_gen_px / W
    w, h = W*s, H*s
    pad = 0.25 * w
    src = np.float32([[0,0],[W,0],[W,H],[0,H]])
    j = lambda: rng.uniform(-aci, aci) * w
    dst = np.float32([[pad+j(), pad+j()], [pad+w+j(), pad+j()], [pad+w+j(), pad+h+j()], [pad+j(), pad+h+j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    out_w, out_h = int(w + 2*pad), int(h + 2*pad)
    arka = rng.integers(60, 160, size=3).tolist()
    out = cv2.warpPerspective(img, M, (out_w, out_h), flags=cv2.INTER_AREA, borderValue=arka)
    if bulanik > 0: out = cv2.GaussianBlur(out, (0,0), bulanik)
    out = np.clip(out + rng.normal(0, gurultu, out.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, jpeg]); out = cv2.imdecode(enc, 1)
    g = dict(gt); g['koseler_px'] = dst.tolist(); g['plaka_gen_px'] = hedef_gen_px
    return out, g
