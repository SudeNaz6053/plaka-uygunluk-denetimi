"""YOLOv8 ONNX modelini GPU'suz (onnxruntime) calistirir; Ultralytics predict ile ayni on/son isleme."""
import numpy as np, cv2, onnxruntime as ort

class OnnxYOLO:
    names = {0: 'char', 1: 'plate', 2: 'tr_strip'}
    def __init__(self, yol, imgsz=640):
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.s = ort.InferenceSession(yol, so, providers=['CPUExecutionProvider'])
        self.inp = self.s.get_inputs()[0].name; self.sz = imgsz
    def _letterbox(self, img):
        h, w = img.shape[:2]; r = min(self.sz / h, self.sz / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = (self.sz - nw) / 2, (self.sz - nh) / 2
        im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
        top, left = round(dh - 0.1), round(dw - 0.1)
        im = cv2.copyMakeBorder(im, top, self.sz - nh - top, left, self.sz - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return im, r, left, top
    def predict(self, img, conf=0.25, iou=0.7):
        im, r, px, py = self._letterbox(img)
        x = im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.s.run(None, {self.inp: np.ascontiguousarray(x)})[0][0].T   # (8400, 4+nc)
        sc = out[:, 4:]; cls = sc.argmax(1); cf = sc.max(1); m = cf > conf
        b, cls, cf = out[m, :4], cls[m], cf[m]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - px) / r; xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - py) / r
        h, w = img.shape[:2]; xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w); xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        keep = []
        for c in np.unique(cls):                     # sinif bazli NMS
            i = np.where(cls == c)[0]
            bb = [[float(a), float(bq), float(cq - a), float(d - bq)] for a, bq, cq, d in xyxy[i]]
            k = cv2.dnn.NMSBoxes(bb, cf[i].tolist(), conf, iou)
            keep += list(i[np.array(k).reshape(-1)]) if len(k) else []
        keep = np.array(sorted(keep, key=lambda j: -cf[j]), dtype=int)
        return xyxy[keep], cls[keep], cf[keep]

def tespit(model, img, conf=0.25):
    """olcum.Olcer'in bekledigi sozluk: plaka/TR icin en guvenilir kutu, tum karakterler."""
    b, c, f = model.predict(img, conf=conf)
    t = dict(plate=None, tr_strip=None, chars=[]); en = {}
    for bb, cc, ff in zip(b.tolist(), c.tolist(), f.tolist()):
        ad = model.names[int(cc)]
        if ad == 'char': t['chars'].append(bb)
        elif ff > en.get(ad, -1): t[ad] = bb; en[ad] = ff
    return t
