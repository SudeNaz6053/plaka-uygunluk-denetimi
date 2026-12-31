"""Sentetik test kumesinde H3 ve H4 degerlendirmesi.

Dogru deger (ground truth): ayni plakanin bozunumsuz, duz (ideal) cizimi ayni olcum yontemiyle
olculur; sentetik goruntudeki olcum bununla karsilastirilir. Uzunluk hatalari orijinal goruntunun
pikseline cevrilir (hata_px = hata_mm * plaka_gen_px / 520).

Kullanim: python degerlendir.py <templates> <synthetic> <cikti_dizini> [tespit_dizini]
  tespit_dizini verilmezse synthetic/labels (dogru kutular) kullanilir; verilirse YOLO tahminleri
  (ayni bicimde: sinif xc yc w h [conf]) kullanilir.
"""
import sys, json, copy
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import olcum, sentetik

SINIF = {0: 'char', 1: 'plate', 2: 'tr_strip'}

def etiket_oku(yol, W, H):
    t = dict(plate=None, tr_strip=None, chars=[]); conf = {}
    if not Path(yol).exists(): return t
    for l in open(yol):
        p = l.split()
        if len(p) < 5: continue
        c = int(p[0]); xc, yc, w, h = map(float, p[1:5]); cf = float(p[5]) if len(p) > 5 else 1.0
        b = [(xc-w/2)*W, (yc-h/2)*H, (xc+w/2)*W, (yc+h/2)*H]
        n = SINIF.get(c)
        if n == 'char': t['chars'].append(b)
        elif n in ('plate', 'tr_strip') and cf >= conf.get(n, -1): t[n] = b; conf[n] = cf
    return t

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0

def ideal_olc(o, u, g):
    img, _ = u.ciz(g['ek'], g['metin'].split(), g['kusur'])
    P = sentetik.PX
    t = dict(plate=[0, 0, img.shape[1], img.shape[0]], tr_strip=None,
             chars=[[c['kutu_mm'][0]*P, c['kutu_mm'][1]*P, c['kutu_mm'][2]*P, c['kutu_mm'][3]*P] for c in g['karakterler']])
    k = np.float32([[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]])
    return o.olc(img, t, koseler=k)

def calistir(templates, synthetic, cikis, tespit_dir=None, gecis_kalibrasyon=True):
    o = olcum.Olcer(templates); u = sentetik.Uretici(templates)
    syn = Path(synthetic); out = Path(cikis); out.mkdir(parents=True, exist_ok=True)
    lab_dir = Path(tespit_dir) if tespit_dir else syn / 'labels'
    satirlar = []; h3 = []
    for gp in sorted((syn / 'gt').glob('*.json')):
        g = json.load(open(gp)); ad = gp.stem
        img = cv2.imread(str(syn / 'images' / f'{ad}.jpg')); H, W = img.shape[:2]
        t = etiket_oku(lab_dir / f'{ad}.txt', W, H)
        ide = ideal_olc(o, u, g)
        r = dict(dosya=ad, kusur_turu=g['kusur_turu'], plaka_gen_px=g['plaka_gen_px'])
        if t['plate'] is None:
            r['tespit'] = False; satirlar.append(r); continue
        s = o.olc(img, t); r['tespit'] = True; r['kose_yontemi'] = s['yontem']
        # H3: karakter kutulama - goruntu duzleminde, bulunan siki kutu ile dogru karakter kutusu IoU >= 0.5
        bek = [c['kutu_px'] for c in g['karakterler']]; bul = s['karakter_kutulari_px']; kul = set()
        dogru = 0
        for b in bek:
            en, j = 0, -1
            for i, c in enumerate(bul):
                if i in kul: continue
                v = iou(b, c)
                if v > en: en, j = v, i
            if en >= 0.5: dogru += 1; kul.add(j)
        h3.append((len(bek), dogru, len(bul)))
        r.update(karakter_beklenen=len(bek), karakter_dogru=dogru, karakter_bulunan=len(bul))
        # H4: olcumler ve hatalar
        px = g['plaka_gen_px'] / 520.0
        for ad_, a in [('yukseklik_mm', 'yukseklik_mm'), ('kalinlik_mm', 'kalinlik_mm'), ('grup_ici_mm', 'grup_ici_mm')]:
            r[ad_] = s[a]; r[ad_ + '_dogru'] = ide[a]
            r[ad_.replace('_mm', '_hata_px')] = None if s[a] is None or ide[a] is None else abs(s[a]-ide[a])*px
        if s['grup_arasi_mm'] and ide['grup_arasi_mm']:
            r['grup_arasi_hata_px'] = float(np.mean([abs(a-b) for a, b in zip(s['grup_arasi_mm'], ide['grup_arasi_mm'])]))*px
        for k in ['kontrast', 'font_skoru', 'tr_mavi_oran', 'tr_gen_mm', 'tr_yuk_mm', 'format']:
            r[k] = s[k]
        r['format_dogru'] = g['ek']
        # kararlar: sayisal ozellikler icin dogru karar = ideal olcumun karari;
        # kontrast/TR/yazi tipi icin dogru karar = uretilen kusur
        kd = dict(olcum.Olcer.karar(ide, belirsizlik=False))
        kd['kontrast'] = 'uygun degil' if g['kusur_turu'] == 'karartma' else 'uygun'
        kd['tr_seridi'] = 'uygun degil' if g['kusur_turu'] == 'tr_yok' else 'uygun'
        kd['yazi_tipi'] = 'uygun degil' if g['kusur_turu'] == 'farkli_font' else 'uygun'
        for k in ['tr_seridi', 'kontrast', 'yukseklik', 'kalinlik', 'aralik', 'yazi_tipi']:
            r['karar_' + k] = s['kararlar'][k]; r['dogru_' + k] = kd[k]
        satirlar.append(r)
    d = pd.DataFrame(satirlar)
    d.to_csv(out / 'sentetik_olcumler.csv', index=False)
    return d, h3

def ozet(d, h3):
    bek = sum(a for a, _, _ in h3); dog = sum(b for _, b, _ in h3)
    s = {'plaka_tespit_orani': d['tespit'].mean(), 'karakter_dogru_kutulama': dog / bek if bek else None}
    for k in ['yukseklik_hata_px', 'kalinlik_hata_px', 'grup_ici_hata_px', 'grup_arasi_hata_px']:
        s['MAE_' + k] = d[k].mean()
    for k in ['tr_seridi', 'kontrast', 'yukseklik', 'kalinlik', 'aralik', 'yazi_tipi']:
        m = d['karar_' + k].notna() & ~d['karar_' + k].isin(['sinirda', 'olculemedi'])
        s['karar_dogrulugu_' + k] = (d.loc[m, 'karar_' + k] == d.loc[m, 'dogru_' + k]).mean()
        s['sinirda_orani_' + k] = (d['karar_' + k] == 'sinirda').mean()
    mk = d['karar_yukseklik'] != 'olculemedi'
    s['olculebilen_orani'] = mk.mean()
    for k in ['yukseklik_hata_px', 'kalinlik_hata_px', 'grup_ici_hata_px', 'grup_arasi_hata_px']:
        s['MAE_' + k + '_olculebilen'] = d.loc[mk, k].mean()
    return s

if __name__ == '__main__':
    a = sys.argv
    d, h3 = calistir(a[1], a[2], a[3], a[4] if len(a) > 4 else None)
    s = ozet(d, h3)
    for k, v in s.items(): print(f'{k:40s} {v:.3f}' if isinstance(v, float) else (k, v))
