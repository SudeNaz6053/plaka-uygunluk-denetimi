"""H1: en az 300 sentetik plaka uretir; her plakanin ozellik degerleri kayitlidir.
Cikti: synthetic/images/*.jpg, synthetic/labels/*.txt (YOLO: char=0, plate=1, tr_strip=2),
synthetic/gt/*.json (tam dogru cevap), synthetic/sentetik_ozet.csv"""
import sys, json, random, csv
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import sentetik

SEED = 42
def uret(templates, cikis, n=300):
    random.seed(SEED); rng = np.random.default_rng(SEED)
    u = sentetik.Uretici(templates)
    out = Path(cikis); [ (out/d).mkdir(parents=True, exist_ok=True) for d in ('images','labels','gt') ]
    # kusur plani: %40 kusursuz, kalan 6 kusur turu esit
    turler = ['yok']*120 + ['yukseklik','kalinlik_kalin','kalinlik_ince','aralik','karartma','tr_yok','farkli_font']*26
    turler = turler[:n]; random.shuffle(turler)
    sat = []
    for i, tur in enumerate(turler):
        k = {}
        if tur == 'yukseklik': k['yukseklik_carpani'] = round(random.choice([0.80,0.85,0.90,1.08]),2)
        elif tur == 'kalinlik_kalin': k['kalinlik_mm'] = round(random.uniform(1.5,3.5),1)
        elif tur == 'kalinlik_ince': k['kalinlik_mm'] = -round(random.uniform(1.5,2.5),1)
        elif tur == 'aralik': k['aralik_kaydirma_mm'] = round(random.choice([-1,1])*random.uniform(8,20),1)
        elif tur == 'karartma': k['karartma'] = round(random.uniform(0.35,0.75),2)
        elif tur == 'tr_yok': k['tr_yok'] = True
        elif tur == 'farkli_font': k['farkli_font'] = True
        img, gt = u.ciz(kusur=k)
        gen = int(np.clip(rng.lognormal(np.log(185), 0.25), 110, 320))   # gercek verideki plaka genisligine benzer
        b, g = sentetik.bozunum(img, gt, gen, rng, aci=0.05, bulanik=rng.uniform(0.3,1.0), gurultu=rng.uniform(2,6), jpeg=int(rng.integers(70,95)))
        # mm -> goruntu pikseli (homografi)
        src = np.float32([[0,0],[520,0],[520,110],[0,110]]); M = cv2.getPerspectiveTransform(src, np.float32(g['koseler_px']))
        def kutu(x0,y0,x1,y1):
            p = cv2.perspectiveTransform(np.float32([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]]), M)[0]
            return [float(p[:,0].min()), float(p[:,1].min()), float(p[:,0].max()), float(p[:,1].max())]
        H, W = b.shape[:2]; yolo = []
        def ekle(c, bx): x0,y0,x1,y1 = bx; yolo.append(f"{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
        ekle(1, kutu(0,0,520,110))
        if 'tr_seridi_mm' in g: g['tr_seridi_px'] = kutu(*g['tr_seridi_mm']); ekle(2, g['tr_seridi_px'])
        for c in g['karakterler']: c['kutu_px'] = kutu(*c['kutu_mm']); ekle(0, c['kutu_px'])
        ad = f"sen_{i:04d}"
        cv2.imwrite(str(out/'images'/f'{ad}.jpg'), b)
        (out/'labels'/f'{ad}.txt').write_text('\n'.join(yolo)+'\n')
        g['kusur_turu'] = tur; g['mm_per_px'] = 520/gen
        json.dump(g, open(out/'gt'/f'{ad}.json','w'), ensure_ascii=False, indent=1)
        sat.append(dict(dosya=ad, ek=g['ek'], metin=g['metin'], kusur_turu=tur, kusur=json.dumps(k), plaka_gen_px=gen,
                        mm_per_px=round(520/gen,3), karakter_yuk_mm=round(77*k.get('yukseklik_carpani',1),1),
                        kalinlik_degisim_mm=k.get('kalinlik_mm',0), aralik_kaydirma_mm=k.get('aralik_kaydirma_mm',0),
                        karartma=k.get('karartma',0), tr_var=not k.get('tr_yok',False), standart_font=not k.get('farkli_font',False)))
    with open(out/'sentetik_ozet.csv','w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(sat[0])); w.writeheader(); w.writerows(sat)
    return sat

if __name__ == '__main__':
    t = sys.argv[1] if len(sys.argv)>1 else 'templates'; c = sys.argv[2] if len(sys.argv)>2 else 'synthetic'
    s = uret(t, c); print(len(s), 'sentetik plaka uretildi ->', c)
