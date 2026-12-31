"""Turk tescil plakasi gorsel standart uygunluk olcumu (H3 + H4).

Girdi : BGR goruntu + YOLO tespitleri (plate, tr_strip, char kutulari, goruntu pikseli)
Cikti : her ozellik icin olculen deger, referans deger ve uygunluk durumu (siniflandirma YOK).

Ders konulari:
  - Geometrik donusum : plaka koselerinden perspektif duzeltme, 520 mm uzerinden mm/piksel olcegi
  - Renk uzaylari     : HSV ile TR seridindeki mavi alan, Lab-L ile zemin-yazi kontrasti
  - Esikleme + morfoloji + bagli bilesen : karakter piksellerinin ayrilmasi, siki karakter kutusu
  - Mesafe donusumu   : harf kalinligi
  - Sablon esleme     : yazi tipi benzerligi (Ek-5 harf sablonlari)

Referans: Araclarin Satis, Devir ve Tescil Hizmetlerinin Yurutulmesi Hakkinda Yonetmelik
(RG 31.01.2018/30318; son degisiklik RG 09.04.2026/33219), md. 33, Ek-5/A-F, Ek-5/M, Ek-7.
Yalnizca ucretsiz kutuphaneler: numpy, opencv, pyyaml.
"""
import cv2, numpy as np, yaml
from pathlib import Path

S = 4                       # duzeltilmis plakada mm basina piksel
# Bulunan acik renkli plaka yuzeyinin kenarlardan icerisi (mm): sol, ust, sag, alt.
# Siyah bordur ve goruntu bulanikligi nedeniyle; sentetik kumede olculup kalibre edildi.
IC = (7.4, 6.9, 1.8, 1.4)
TUTARLILIK_ESIK = 6.0     # mm; ust/alt cizgi dagilimi bundan buyukse geometrik olcumler 'olculemedi'
KUTU_ESIK = 6.0           # YOLO kutusu koseleri icin esik; 3.0 denendi (sentetikte daha dogru karar, gercekte daha az olculebilen plaka) - bkz. rapor
PW, PH = 520, 110           # plaka olculeri (mm)
GENISLIK, YUKSEKLIK = 36.0, 77.0

# Referanslar ve toleranslar (sentetik veriyle kalibre edilir; bkz. kalibre_et)
REF = dict(
    yukseklik=(77.0, 4.0),          # mm, +-mm
    kalinlik=(10.0, 2.5),           # mm (Ek-5 ciziminden turetildi)
    grup_ici=(10.0, 3.0),           # mm (bosluk = merkez araligi - 36)
    grup_arasi_tol=5.0,             # mm
    tr_gen=(40.0, 6.0), tr_yuk=(100.0, 8.0),
    kontrast_min=0.60,              # Michelson, Lab-L
    font_min=0.70,                  # sablon esleme skoru
    mavi_min=0.30,                  # TR alaninda mavi piksel orani
)

class Olcer:
    def __init__(self, templates_dir):
        d = Path(templates_dir)
        self.fmt = yaml.safe_load(open(d / 'plaka_formatlari.yaml', encoding='utf-8'))['formatlar']
        self.sablon = {}
        for p in sorted((d / 'sablon').glob('*.png')):
            g = cv2.imread(str(p), 0)
            m = (g < 128).astype(np.uint8)
            self.sablon[p.stem] = self._norm(m)

    # ---------------------------------------------------------------- yardimcilar
    @staticmethod
    def _norm(m, w=24, h=52):
        ys, xs = np.where(m > 0)
        if len(ys) == 0: return np.zeros((h, w), np.float32)
        m = m[ys.min():ys.max()+1, xs.min():xs.max()+1]
        r = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(r, (3, 3), 0)

    @staticmethod
    def sirala(P):
        P = np.asarray(P, np.float32)
        s = P.sum(1); d = P[:, 0] - P[:, 1]
        return np.float32([P[np.argmin(s)], P[np.argmax(d)], P[np.argmax(s)], P[np.argmin(d)]])

    # ---------------------------------------------------------------- H3: koseler
    def plaka_koseleri(self, img, pbox):
        for siki in (True, False):
            q, y = self._koseler(img, pbox, siki)
            if y == 'maske': return q, y
        return q, y

    def _koseler(self, img, pbox, siki=True):
        """Plaka kutusu icinde plaka yuzeyini (beyaz zemin + mavi TR) bulup 4 kose dondurur.
        Basarisiz olursa YOLO kutusunun koselerine doner (yontem='kutu')."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = pbox; bw, bh = x1 - x0, y1 - y0
        mx, my = 0.08 * bw, 0.25 * bh
        cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
        kutu = self.sirala([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size == 0: return kutu, 'kutu'
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        V, Sat, Hh = hsv[..., 2], hsv[..., 1], hsv[..., 0]
        thr, _ = cv2.threshold(V, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        acik = ((V > max(thr, 0.6 * float(np.percentile(V, 98)))) & (Sat < 50)) if siki else (V > thr) & (Sat < 80)
        mavi = (Hh > 95) & (Hh < 130) & (Sat > 70) & (V > 35)
        sol = np.zeros_like(mavi); sol[:, : int(x0 - cx0 + 0.18 * bw)] = True   # TR yalnizca solda aranir
        mavi &= sol
        m = ((acik | mavi) * 255).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 4)
        if n < 2: return kutu, 'kutu'
        # kutu merkezine en yakin buyuk bilesen (siyah bordurun icindeki plaka yuzeyi)
        ccx, ccy = (x0 + x1) / 2 - cx0, (y0 + y1) / 2 - cy0
        adaylar = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:4]
        ch, cw = m.shape
        def puan(i):
            x, y, w, h, a = st[i]
            icerir = x <= ccx <= x + w and y <= ccy <= y + h
            kenar = (x == 0) + (y == 0) + (x + w >= cw) + (y + h >= ch)
            return (kenar < 2, icerir, a)
        sec = max(adaylar, key=puan)
        mm = (lab == sec).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts: return kutu, 'kutu'
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True); quad = None
        for e in np.linspace(0.01, 0.08, 15):
            a_ = cv2.approxPolyDP(hull, e * peri, True)
            if len(a_) == 4: quad = self.sirala(a_.reshape(4, 2).astype(np.float32)); break
        if quad is None: quad = self.sirala(cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32))
        quad = self._kenar_uydur(cnt.reshape(-1, 2).astype(np.float32), quad)
        quad += np.float32([cx0, cy0]); quad = self.sirala(quad)
        # akla yatkinlik: en-boy orani ve YOLO kutusuyla ortusme
        w_ = (np.linalg.norm(quad[1]-quad[0]) + np.linalg.norm(quad[2]-quad[3])) / 2
        h_ = (np.linalg.norm(quad[3]-quad[0]) + np.linalg.norm(quad[2]-quad[1])) / 2
        oran = w_ / max(h_, 1)
        qx0, qy0 = quad.min(0); qx1, qy1 = quad.max(0)
        ix = max(0, min(qx1, x1) - max(qx0, x0)); iy = max(0, min(qy1, y1) - max(qy0, y0))
        iou = ix * iy / ((qx1-qx0)*(qy1-qy0) + bw*bh - ix*iy + 1e-6)
        if not (3.2 < oran < 6.5) or iou < 0.6: return kutu, 'kutu'
        return quad, 'maske'

    @staticmethod
    def _kenar_uydur(P, quad):
        """Her kenara yakin kontur noktalarina dogru uydurup (fitLine) koseleri kesisimden bulur."""
        L = []
        w = np.linalg.norm(quad[1] - quad[0]); h = np.linalg.norm(quad[3] - quad[0])
        tol = 0.12 * min(w, h)
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]; v = b - a; n_ = np.linalg.norm(v)
            if n_ < 1: return quad
            u = v / n_; nr = np.array([-u[1], u[0]])
            d = (P - a) @ nr; t = (P - a) @ u
            sec = P[(np.abs(d) < tol) & (t > 0.15 * n_) & (t < 0.85 * n_)]
            if len(sec) < 5: return quad
            vx, vy, x0, y0 = cv2.fitLine(sec, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            L.append((np.array([x0, y0]), np.array([vx, vy])))
        out = []
        for i in range(4):
            (p1, d1), (p2, d2) = L[i - 1], L[i]
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) < 1e-6: return quad
            s_ = np.linalg.solve(A, p2 - p1)
            out.append(p1 + s_[0] * d1)
        return np.float32(out)

    def duzelt(self, img, koseler, ic=(0, 0, 0, 0)):
        a, b = ic[0]*S, (PW-ic[2])*S; c, d = ic[1]*S, (PH-ic[3])*S
        dst = np.float32([[a, c], [b, c], [b, d], [a, d]])
        M = cv2.getPerspectiveTransform(np.float32(koseler), dst)
        rect = cv2.warpPerspective(img, M, (PW*S, PH*S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rect, M

    # ---------------------------------------------------------------- H3: karakter ayristirma
    def karakter_maskesi(self, gray, kutu_mm):
        """Duzeltilmis gri goruntude karakter kutusu icinde Otsu + morfoloji + bagli bilesen."""
        x0, y0, x1, y1 = kutu_mm; p = 3.0
        X0, Y0 = int(max(0, (x0-p)*S)), int(max(0, (y0-p)*S))
        X1, Y1 = int(min(PW*S, (x1+p)*S)), int(min(PH*S, (y1+p)*S))
        c = gray[Y0:Y1, X0:X1]
        if c.size == 0: return None
        c = cv2.GaussianBlur(c, (5, 5), 0)
        _, b = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
        if n < 2: return None
        # kutunun cekirdegiyle en cok ortusen buyuk bilesen
        cx0, cy0 = int((x0-X0/S)*S), int((y0-Y0/S)*S); cx1, cy1 = int((x1-X0/S)*S), int((y1-Y0/S)*S)
        en, sec = 0, None
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            ic = (lab[max(0,cy0):cy1, max(0,cx0):cx1] == i).sum()
            if ic > en and a > 30: en, sec = ic, i
        if sec is None: return None
        m = (lab == sec).astype(np.uint8)
        ys, xs = np.where(m)
        sik = [ (X0+xs.min())/S, (Y0+ys.min())/S, (X0+xs.max()+1)/S, (Y0+ys.max()+1)/S ]
        return dict(maske=m, ofset=(X0, Y0), kutu_mm=sik)

    @staticmethod
    def kalinlik_mm(m):
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        if dt.max() < 1: return None
        sirt = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 1.0)
        v = dt[sirt]
        if len(v) == 0: return None
        return float(2 * np.median(v) / S)

    KESMELER = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)

    def font_skoru(self, m):
        """Harf maskesi Ek-5 sablonlariyla karsilastirilir (TM_CCOEFF_NORMED, en iyi eslesme).
        v4: duzeltmeden sonra kalan hafif egikligi gidermek icin harf, karsilastirmadan once
        yatay kesme (shear) ile -0.20..+0.20 araliginda egilir; en iyi eslesen hal kullanilir."""
        H, W = m.shape[:2]
        m8 = (m > 0).astype(np.uint8)
        best = -1
        for k in self.KESMELER:
            mm = m8 if k == 0 else cv2.warpAffine(m8, np.float32([[1, k, -k * H / 2], [0, 1, 0]]), (W, H), flags=cv2.INTER_NEAREST)
            a = self._norm(mm)
            for t in self.sablon.values():
                best = max(best, float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)[0, 0]))
        return best

    # ---------------------------------------------------------------- H4: tum olcum
    def olc(self, img, tespit, koseler=None):
        """tespit: dict(plate=[x0,y0,x1,y1], tr_strip=[...] veya None, chars=[[x0,y0,x1,y1],...])
        Kose adaylari: YOLO kutusu ve plaka yuzeyi maskesi; karakterlerin ust ve alt cizgilerinin en duz
        oldugu (en tutarli) duzeltme secilir. TR seridini duzeltilmis plakanin sol bolgesi disinda birakan
        aday gecersiz sayilir. Ikisi de guvenilir degilse, egik plakalar icin YOLO kutusunu karakter dizisinin
        egimine gore donduren yedek aday ('donuk') denenir. Referans degerler secimde kullanilmaz."""
        if koseler is not None:
            return self._olc(img, tespit, np.float32(koseler), 'verilen')
        x0, y0, x1, y1 = tespit['plate']
        adaylar = [self._olc(img, tespit, self.sirala([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), 'kutu')]
        q, y = self.plaka_koseleri(img, tespit['plate'])
        if y == 'maske': adaylar.append(self._olc(img, tespit, q, 'maske'))
        for a in adaylar: self._skorla(img, tespit, a)
        s = min(adaylar, key=lambda a: a['skor'])
        if s['skor'] > self._esik(s):
            q = self.donuk_kutu_koseleri(tespit)
            if q is not None:
                d = self._skorla(img, tespit, self._olc(img, tespit, q, 'donuk'))
                if d['skor'] < s['skor']: s = d
        if s['skor'] > self._esik(s):
            for k in ['tr_seridi', 'yukseklik', 'kalinlik', 'aralik', 'yazi_tipi']:
                s['kararlar'][k] = 'olculemedi'
        elif s['yontem'] == 'donuk':
            # dondurulmus kutu perspektifi duzeltmez: yatay olcege bagli olcumler guvenilir sayilmaz
            for k in ['tr_seridi', 'aralik', 'yazi_tipi']:
                s['kararlar'][k] = 'olculemedi'
        return s

    @staticmethod
    def _esik(s):
        return KUTU_ESIK if s['yontem'] == 'kutu' else TUTARLILIK_ESIK

    def _skorla(self, img, tespit, a):
        """skor = tutarlilik (+100 TR seridi disarida kaldiysa)."""
        a['tr_icinde'] = True
        tr = tespit.get('tr_strip')
        if tr is not None and a['yontem'] != 'maske':
            _, M = self.duzelt(img, np.float32(a['koseler']))
            c = cv2.perspectiveTransform(np.float32([[[(tr[0]+tr[2])/2, (tr[1]+tr[3])/2]]]), M)[0, 0] / S
            a['tr_icinde'] = bool(-5 <= c[0] <= 55 and 0 <= c[1] <= PH)
        a['skor'] = a['tutarlilik'] + (0 if a['tr_icinde'] else 100)
        return a

    def donuk_kutu_koseleri(self, tespit):
        """Eksen hizali YOLO plaka kutusuna sigan, karakter dizisinin egimiyle dondurulmus dikdortgen."""
        ch = tespit.get('chars', [])
        if len(ch) < 3: return None
        c = np.array([[(b[0]+b[2])/2, (b[1]+b[3])/2] for b in ch])
        if np.ptp(c[:, 0]) < 1: return None
        for _ in range(2):          # egime uymayan karakterleri at
            r = c[:, 1] - np.polyval(np.polyfit(c[:, 0], c[:, 1], 1), c[:, 0])
            k = np.abs(r) <= max(2.5 * np.median(np.abs(r)), 1.0)
            if k.sum() >= 3: c = c[k]
        th = float(np.arctan(np.polyfit(c[:, 0], c[:, 1], 1)[0]))
        if abs(th) > np.radians(20): return None
        x0, y0, x1, y1 = tespit['plate']; W, H = x1-x0, y1-y0
        cs, sn = np.cos(th), abs(np.sin(th)); d = cs*cs - sn*sn
        if d < 0.3: return None
        w, h = (W*cs - H*sn) / d, (H*cs - W*sn) / d
        if w <= 0 or h <= 0 or h < 0.03*w: return None
        cx, cy = (x0+x1)/2, (y0+y1)/2
        u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
        p = [np.array([cx, cy]) + sx*w/2*u + sy*h/2*v for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        return self.sirala(np.float32(p))

    def _olc(self, img, tespit, koseler, yontem):
        rect, M = self.duzelt(img, koseler, IC if yontem == 'maske' else (0, 0, 0, 0))
        lab = cv2.cvtColor(rect, cv2.COLOR_BGR2LAB); L = lab[..., 0]
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        plaka_px = float((np.linalg.norm(koseler[1]-koseler[0]) + np.linalg.norm(koseler[2]-koseler[3])) / 2)
        if yontem == 'maske': plaka_px *= PW / (PW - IC[0] - IC[2])
        mm_px = PW / plaka_px
        sonuc = dict(yontem=yontem, koseler=np.asarray(koseler).tolist(), plaka_gen_px=plaka_px, mm_per_px=mm_px)

        # karakter kutularini duzeltilmis duzleme tasi
        karakterler = []
        for b in tespit.get('chars', []):
            x0, y0, x1, y1 = b
            p = cv2.perspectiveTransform(np.float32([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]]), M)[0] / S
            kb = [float(p[:,0].min()), float(p[:,1].min()), float(p[:,0].max()), float(p[:,1].max())]
            if kb[2] < 45 or kb[0] > PW - 5 or kb[3] < 5 or kb[1] > PH - 5: continue   # TR alani / plaka disi
            k = self.karakter_maskesi(gray, kb)
            if k is None: continue
            k['yolo_mm'] = kb
            karakterler.append(k)
        karakterler.sort(key=lambda k: k['kutu_mm'][0])
        sonuc['karakter_sayisi'] = len(karakterler)
        sonuc['karakter_kutulari_mm'] = [k['kutu_mm'] for k in karakterler]
        Mi = np.linalg.inv(M); kp = []
        for k in karakterler:
            x0, y0, x1, y1 = [v * S for v in k['kutu_mm']]
            p = cv2.perspectiveTransform(np.float32([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]]), Mi)[0]
            kp.append([float(p[:,0].min()), float(p[:,1].min()), float(p[:,0].max()), float(p[:,1].max())])
        sonuc['karakter_kutulari_px'] = kp

        # 1) karakter yuksekligi
        h = [k['kutu_mm'][3]-k['kutu_mm'][1] for k in karakterler]
        sonuc['yukseklik_mm'] = float(np.median(h)) if h else None
        # 2) harf kalinligi
        t = [self.kalinlik_mm(k['maske']) for k in karakterler]; t = [x for x in t if x]
        sonuc['kalinlik_mm'] = float(np.median(t)) if t else None
        # 3) araliklar (merkez araligi - 36 mm = standart kutular arasi bosluk)
        sonuc.update(self._araliklar(karakterler))
        # 4) TR seridi
        sonuc.update(self._tr(rect, tespit.get('tr_strip'), M))
        # 5) kontrast / karartma
        sonuc['kontrast'] = self._kontrast(L, karakterler)
        sonuc['zemin_L'] = self._zemin(L, karakterler)
        # 6) yazi tipi
        f = [self.font_skoru(k['maske']) for k in karakterler]
        sonuc['font_skoru'] = float(np.median(f)) if f else None
        if len(karakterler) >= 3:
            ust = [k['kutu_mm'][1] for k in karakterler]; alt = [k['kutu_mm'][3] for k in karakterler]
            sonuc['tutarlilik'] = float(np.std(ust) + np.std(alt))
        else:
            sonuc['tutarlilik'] = 99.0
        sonuc['kararlar'] = self.karar(sonuc)

        sonuc['_rect'] = rect
        return sonuc

    def _araliklar(self, K):
        r = dict(grup_ici_mm=None, grup_arasi_mm=None, format=None, grup_arasi_ref=None, gruplar=None)
        if len(K) < 4: return r
        c = [(k['kutu_mm'][0]+k['kutu_mm'][2])/2 for k in K]
        d = np.diff(c)
        buyuk = sorted(np.argsort(d)[-2:])
        ici = [x for i, x in enumerate(d) if i not in buyuk]
        r['grup_ici_mm'] = float(np.median(ici) - GENISLIK) if ici else None
        r['grup_arasi_mm'] = [float(d[i] - GENISLIK) for i in buyuk]
        g = [buyuk[0]+1, buyuk[1]-buyuk[0], len(K)-buyuk[1]-1]
        r['gruplar'] = g
        for ek, f in self.fmt.items():
            if f['gruplar'] == g:
                r['format'] = ek; r['grup_arasi_ref'] = f['grup_bosluklari_mm']; break
        return r

    def _tr(self, rect, tr_box, M):
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        bolge = hsv[int(3*S):int(107*S), 0:int(50*S)]
        Hh, Sa, V = bolge[..., 0], bolge[..., 1], bolge[..., 2]
        mavi = ((Hh > 95) & (Hh < 130) & (Sa > 70) & (V > 35)).astype(np.uint8)
        oran = float(mavi.mean())
        r = dict(tr_mavi_oran=oran, tr_yolo=tr_box is not None, tr_gen_mm=None, tr_yuk_mm=None, tr_yazi=None)
        if oran > 0.05:
            sut = mavi.mean(0); sat_ = mavi.mean(1)
            xs = np.where(sut > 0.5)[0]; ys = np.where(sat_ > 0.5)[0]
            if len(xs) and len(ys):
                r['tr_gen_mm'] = float(len(xs) / S)
                r['tr_yuk_mm'] = float(len(ys) / S)
                ic = bolge[ys.min():ys.max()+1, xs.min():xs.max()+1]
                beyaz = ((ic[..., 1] < 70) & (ic[..., 2] > 150)).mean()
                r['tr_yazi'] = bool(0.02 < beyaz < 0.45)       # mavi alanda "TR" yazisi var mi
        return r

    @staticmethod
    def _yazi_maskesi(shape, K):
        m = np.zeros(shape, np.uint8)
        for k in K:
            X0, Y0 = k['ofset']; mk = k['maske']
            m[Y0:Y0+mk.shape[0], X0:X0+mk.shape[1]] |= mk
        return m

    def _kontrast(self, L, K):
        if not K: return None
        m = self._yazi_maskesi(L.shape, K)
        yazi = L[m > 0]
        z = np.zeros_like(m); z[int(10*S):int(100*S), int(52*S):int(510*S)] = 1
        z[cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0] = 0
        zemin = L[z > 0]
        if len(yazi) < 20 or len(zemin) < 20: return None
        Ib, If = float(np.median(zemin)), float(np.percentile(yazi, 30))
        return (Ib - If) / (Ib + If + 1e-6)

    def _zemin(self, L, K):
        m = self._yazi_maskesi(L.shape, K)
        z = np.zeros_like(m); z[int(10*S):int(100*S), int(52*S):int(510*S)] = 1
        z[cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0] = 0
        v = L[z > 0]
        return float(np.median(v)) if len(v) else None

    # ---------------------------------------------------------------- kararlar
    @staticmethod
    def karar(s, R=REF, belirsizlik=True):
        """Her ozellik icin 'uygun' / 'uygun degil' / 'sinirda'.
        'sinirda': olculen deger tolerans sinirina olcum belirsizligi (1 orijinal piksel) kadar yakin."""
        u = 0.5 * s['mm_per_px'] if belirsizlik else 0.0
        def ic(v, ref, tol):
            if v is None: return None
            e = abs(v - ref)
            if e <= tol - u: return 'uygun'
            if e > tol + u: return 'uygun degil'
            return 'sinirda'
        def birlestir(*k):
            k = [x for x in k if x is not None]
            if not k: return None
            if 'uygun degil' in k: return 'uygun degil'
            if 'sinirda' in k: return 'sinirda'
            return 'uygun'
        def esik(v, t, bant):
            if v is None: return None
            if v >= t + bant: return 'uygun'
            if v < t - bant: return 'uygun degil'
            return 'sinirda'
        k = {}
        if s['tr_mavi_oran'] < R['mavi_min'] or s['tr_gen_mm'] is None:
            k['tr_seridi'] = 'uygun degil'
        else:
            k['tr_seridi'] = birlestir(ic(s['tr_gen_mm'], *R['tr_gen']), ic(s['tr_yuk_mm'], *R['tr_yuk']))
        bk = 0.02 if belirsizlik else 0.0
        k['kontrast'] = esik(s['kontrast'], R['kontrast_min'], bk)
        k['yukseklik'] = ic(s['yukseklik_mm'], *R['yukseklik'])
        k['kalinlik'] = ic(s['kalinlik_mm'], *R['kalinlik'])
        a = ic(s['grup_ici_mm'], *R['grup_ici'])
        if a is not None and s['grup_arasi_ref'] is not None:
            a = birlestir(a, *[ic(m, r, R['grup_arasi_tol']) for m, r in zip(s['grup_arasi_mm'], s['grup_arasi_ref'])])
        elif a is not None and s['format'] is None:
            a = 'uygun degil'      # grup duzeni hicbir Ek-5 formatina uymuyor
        k['aralik'] = a
        k['yazi_tipi'] = esik(s['font_skoru'], R['font_min'], bk)
        return k

def ciz(img, s, tespit=None):
    """Isaretli goruntu: koseler, karakter kutulari, ozet."""
    o = img.copy()
    q = np.int32(s['koseler'])
    cv2.polylines(o, [q], True, (0, 255, 0), 1, cv2.LINE_AA)
    if tespit:
        for b in tespit.get('chars', []):
            cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
        if tespit.get('tr_strip') is not None:
            b = tespit['tr_strip']; cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 1)
    return o


def tablo(s, R=REF):
    """Ozellik bazli rapor satirlari: (ozellik, olculen, referans, durum)."""
    f = lambda v, n=1: '-' if v is None else f'{v:.{n}f}'
    k = s['kararlar']; d = lambda b: '-' if b is None else {'uygun': 'Uygun', 'uygun degil': 'Uygun degil', 'sinirda': 'Sinirda (olcum belirsizligi icinde)', 'olculemedi': 'Olculemedi (duzeltme guvenilir degil)'}[b]
    ga = '-' if not s['grup_arasi_mm'] else ' / '.join(f(x) for x in s['grup_arasi_mm'])
    gr = '-' if not s['grup_arasi_ref'] else ' / '.join(str(x) for x in s['grup_arasi_ref'])
    return [
        ('TR seridi', f"mavi oran {f(s['tr_mavi_oran'],2)}; {f(s['tr_gen_mm'])} x {f(s['tr_yuk_mm'])} mm", '40 x 100 mm (Ek-5/M)', d(k['tr_seridi'])),
        ('Zemin-yazi kontrasti', f(s['kontrast'], 2), f">= {R['kontrast_min']}", d(k['kontrast'])),
        ('Karakter yuksekligi', f(s['yukseklik_mm']) + ' mm', '77 +- 4 mm (Ek-5)', d(k['yukseklik'])),
        ('Harf kalinligi', f(s['kalinlik_mm']) + ' mm', f"{R['kalinlik'][0]:.0f} +- {R['kalinlik'][1]} mm (Ek-5 cizimi)", d(k['kalinlik'])),
        ('Karakter/grup araliklari', f"grup ici {f(s['grup_ici_mm'])} mm; gruplar arasi {ga} mm; format {s['format'] or '?'}", f"10 mm; {gr} mm", d(k['aralik'])),
        ('Yazi tipi benzerligi', f(s['font_skoru'], 2), f">= {R['font_min']}", d(k['yazi_tipi'])),
    ]
