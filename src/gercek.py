"""H5: gercek goruntulerde olcum, isaretli goruntu + ozellik tablosu, kontrol sayfasi."""
import sys, json
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import olcum, kontrol_sayfasi as ks
from degerlendir import etiket_oku


def rapor_gorseli(img, s):
    """Tek plaka icin isaretli goruntu + tablo (PNG)."""
    k = ks.isaretli_kirpinti(img, s)
    d = cv2.resize(ks.isaretli_duz(s), (640, 136))
    satirlar = olcum.tablo(s)
    h = 26 * (len(satirlar) + 1) + 10
    t = np.full((h, 640, 3), 255, np.uint8)
    cv2.putText(t, 'Ozellik | Olculen | Referans | Durum', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for i, (a, b, c, dd) in enumerate(satirlar):
        renk = (0, 130, 0) if dd == 'Uygun' else ((0, 0, 200) if dd == 'Uygun degil' else (0, 120, 200))
        cv2.putText(t, f'{a}: {b}', (6, 46 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(t, dd, (470, 46 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, renk, 1, cv2.LINE_AA)
    return np.vstack([k, d, t])


def calistir(templates, goruntu_dir, tespit_dir, cikis):
    o = olcum.Olcer(templates)
    out = Path(cikis); (out / 'isaretli').mkdir(parents=True, exist_ok=True)
    yollar = sorted([p for p in Path(goruntu_dir).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    satirlar, kayit = [], []
    for p in yollar:
        img = cv2.imread(str(p))
        if img is None: continue
        H, W = img.shape[:2]
        t = etiket_oku(Path(tespit_dir) / f'{p.stem}.txt', W, H)
        r = dict(dosya=p.name)
        if t['plate'] is None:
            r['durum'] = 'plaka bulunamadi'; satirlar.append(r); continue
        s = o.olc(img, t)
        r.update(durum='olculdu', kose_yontemi=s['yontem'], plaka_gen_px=round(s['plaka_gen_px'], 1),
                 mm_per_px=round(s['mm_per_px'], 2), karakter_sayisi=s['karakter_sayisi'], format=s['format'],
                 yukseklik_mm=s['yukseklik_mm'], kalinlik_mm=s['kalinlik_mm'], grup_ici_mm=s['grup_ici_mm'],
                 grup_arasi_mm=s['grup_arasi_mm'], tr_mavi_oran=s['tr_mavi_oran'], tr_gen_mm=s['tr_gen_mm'],
                 tr_yuk_mm=s['tr_yuk_mm'], kontrast=s['kontrast'], font_skoru=s['font_skoru'])
        for k, v in s['kararlar'].items(): r['karar_' + k] = v
        satirlar.append(r)
        cv2.imwrite(str(out / 'isaretli' / f'{p.stem}.png'), rapor_gorseli(img, s))
        kayit.append(dict(ad=p.name, kirp=ks.isaretli_kirpinti(img, s), duz=ks.isaretli_duz(s),
                          tablo=olcum.tablo(s), yontem=s['yontem']))
    d = pd.DataFrame(satirlar); d.to_csv(out / 'h5_olcumler.csv', index=False)
    ks.olustur(kayit, out / 'kontrol.html')
    return d
