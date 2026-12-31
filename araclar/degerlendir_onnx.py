"""Son surum (v4) sonuclarini GPU'suz yeniden uretir (ONNX model + ayni olcum kodu).
Kullanim: python araclar/degerlendir_onnx.py MODEL.onnx SENTETIK_KLASOR GERCEK_GORUNTU_KLASOR CIKIS_KLASOR
Model ONNX'e Colab'da cevrilir: YOLO('models/plaka_yolov8s_GS.pt').export(format='onnx', imgsz=640)"""
import sys, glob, os, cv2, pandas as pd
from pathlib import Path
KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / 'src')); sys.path.insert(0, str(KOK / 'araclar'))
import olcum, degerlendir as D
from onnx_yolo import OnnxYOLO, tespit

def main(onnx, sentetik, gercek, cikis):
    os.makedirs(cikis, exist_ok=True); m = OnnxYOLO(onnx); tah = Path(cikis) / 'sentetik_tahmin'; tah.mkdir(exist_ok=True)
    for p in sorted(glob.glob(f'{sentetik}/images/*.jpg')):           # YOLO tahminleri (H3/H4 'YOLO ile' sutunu)
        img = cv2.imread(p); H, W = img.shape[:2]; b, c, f = m.predict(img)
        with open(tah / (Path(p).stem + '.txt'), 'w') as o:
            for (x0, y0, x1, y1), cc, ff in zip(b.tolist(), c.tolist(), f.tolist()):
                o.write(f"{cc} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f} {ff:.4f}\n")
    R = {}
    d, h3 = D.calistir(str(KOK / 'templates'), sentetik, f'{cikis}/yolo', tespit_dir=str(tah)); R['YOLO_ile'] = D.ozet(d, h3)
    d, h3 = D.calistir(str(KOK / 'templates'), sentetik, f'{cikis}/dogru'); R['dogru_kutularla'] = D.ozet(d, h3)
    pd.DataFrame(R).round(3).to_csv(f'{cikis}/h3_h4.csv'); print(pd.DataFrame(R).round(3))
    o = olcum.Olcer(str(KOK / 'templates')); r = []
    for p in sorted(glob.glob(f'{gercek}/*')):                         # H5: gercek goruntuler
        img = cv2.imread(p)
        if img is None: continue
        t = tespit(m, img)
        if t['plate'] is None: r.append(dict(dosya=Path(p).name, durum='plaka yok')); continue
        s = o.olc(img, t)
        r.append(dict(dosya=Path(p).name, kose_yontemi=s['yontem'], **{f'karar_{a}': b for a, b in s['kararlar'].items()}))
    pd.DataFrame(r).to_csv(f'{cikis}/h5.csv', index=False)

if __name__ == '__main__':
    main(*sys.argv[1:5])
