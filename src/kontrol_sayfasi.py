"""H5: 50 gercek plaka icin insan dogrulama sayfasi (tek HTML dosyasi, internete baglanmaz).

Her plakada sistemin buldugu plaka siniri (yesil) ve karakter kutulari (kirmizi) gosterilir;
kontrol eden kisi her plaka icin iki soruyu yanitlar ve sonucu CSV olarak indirir.
"""
import base64, json, html
import cv2, numpy as np


def _b64(img, gen=None):
    if gen and img.shape[1] != gen:
        img = cv2.resize(img, (gen, int(img.shape[0] * gen / img.shape[1])), interpolation=cv2.INTER_CUBIC)
    ok, b = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return 'data:image/jpeg;base64,' + base64.b64encode(b.tobytes()).decode()


def isaretli_kirpinti(img, s):
    q = np.float32(s['koseler'])
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    w, h = x1 - x0, y1 - y0
    X0, Y0 = int(max(0, x0 - 0.15 * w)), int(max(0, y0 - 0.6 * h))
    X1, Y1 = int(min(img.shape[1], x1 + 0.15 * w)), int(min(img.shape[0], y1 + 0.6 * h))
    c = img[Y0:Y1, X0:X1].copy()
    k = 640 / max(1, c.shape[1])
    c = cv2.resize(c, (640, max(1, int(c.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
    off = np.float32([X0, Y0])
    cv2.polylines(c, [np.int32((q - off) * k)], True, (0, 200, 0), 2, cv2.LINE_AA)
    for b in s.get('karakter_kutulari_px', []):
        cv2.rectangle(c, (int((b[0] - X0) * k), int((b[1] - Y0) * k)), (int((b[2] - X0) * k), int((b[3] - Y0) * k)), (0, 0, 255), 2)
    return c


def isaretli_duz(s, S=4):
    r = s['_rect'].copy()
    for b in s['karakter_kutulari_mm']:
        cv2.rectangle(r, (int(b[0] * S), int(b[1] * S)), (int(b[2] * S), int(b[3] * S)), (0, 0, 255), 3)
    return r


def olustur(kayitlar, yol):
    """kayitlar: [dict(ad, kirp, duz, tablo=[(ozellik, olculen, referans, durum), ...], yontem)]"""
    veri = []
    for k in kayitlar:
        veri.append(dict(ad=k['ad'], kirp=_b64(k['kirp']), duz=_b64(k['duz'], 1040), yontem=k['yontem'],
                         tablo=[[html.escape(str(x)) for x in row] for row in k['tablo']]))
    sayfa = SABLON.replace('__VERI__', json.dumps(veri))
    open(yol, 'w', encoding='utf-8').write(sayfa)


SABLON = r"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plaka Kontrol Sayfasi (H5)</title>
<style>
body{margin:0;font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;background:#f4f5f7;color:#15181d}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d5d9e0;padding:10px 18px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
#say{font-size:18px;font-weight:700;background:#e8efff;color:#0a3d9e;padding:6px 12px;border-radius:6px}
button{font:inherit;padding:8px 14px;border:1px solid #c9ced8;background:#fff;border-radius:6px;cursor:pointer;min-height:40px}
button.sec{background:#15181d;color:#fff;border-color:#15181d}
button.pri{background:#0a5cff;color:#fff;border-color:#0a5cff}
main{max-width:1100px;margin:0 auto;padding:14px 18px;display:grid;gap:12px}
.kart{background:#fff;border:1px solid #d5d9e0;border-radius:8px;padding:12px}
img{max-width:100%;display:block;border:1px solid #ddd}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #e1e4ea;padding:4px 8px;text-align:left}th{background:#f0f2f5}
.soru{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}
.ipucu{color:#5b6270;font-size:13px}
</style></head><body>
<header>
 <b>Plaka Kontrol Sayfasi</b><span id="say"></span>
 <button id="onceki">&larr; Onceki</button><button id="sonraki" class="pri">Sonraki &rarr;</button>
 <button id="csv">CSV indir</button>
 <span class="ipucu">Goruntuler bilgisayarindan cikmaz. Kisayollar: 1/2 = kose evet/hayir, 3/4/5 = kutu evet/kismen/hayir, Enter = sonraki</span>
</header>
<main>
 <div class="kart"><b>1) Sistemin buldugu plaka siniri (yesil) ve karakterler (kirmizi)</b><img id="kirp"></div>
 <div class="kart"><b>2) Duzeltilmis plaka (520 x 110 mm) ve siki karakter kutulari</b><img id="duz">
   <div class="ipucu" id="yontem"></div></div>
 <div class="kart">
  <div class="soru"><b>Yesil cerceve plakanin kenarlarina oturuyor mu?</b>
   <button data-s="kose" data-v="evet">Evet</button><button data-s="kose" data-v="hayir">Hayir</button></div>
  <div class="soru"><b>Kirmizi kutular karakterleri dogru cevreliyor mu?</b>
   <button data-s="kutu" data-v="evet">Evet (hepsi)</button><button data-s="kutu" data-v="kismen">Kismen (1-2 hata)</button><button data-s="kutu" data-v="hayir">Hayir</button></div>
  <div class="soru"><b>Not (istege bagli):</b><input id="not" style="flex:1;min-width:200px;font:inherit;padding:6px"></div>
 </div>
 <div class="kart"><b>3) Olcum sonuclari</b><table><thead><tr><th>Ozellik</th><th>Olculen</th><th>Referans</th><th>Durum</th></tr></thead><tbody id="tb"></tbody></table></div>
</main>
<script>
{
const V=__VERI__; let i=0; let C={};
try{C=JSON.parse(localStorage.getItem('h5_kontrol')||'{}')}catch(e){}
const $=id=>document.getElementById(id);
const sakla=()=>{try{localStorage.setItem('h5_kontrol',JSON.stringify(C))}catch(e){}};
function goster(){
  const v=V[i], c=C[v.ad]||{};
  $('kirp').src=v.kirp; $('duz').src=v.duz;
  $('yontem').textContent=v.yontem==='maske'?'Plaka siniri goruntuden bulundu.':'Plaka siniri bulunamadi; YOLO kutusu kullanildi (geometrik olcumler guvenilir degil).';
  $('tb').innerHTML=v.tablo.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
  document.querySelectorAll('button[data-s]').forEach(b=>b.classList.toggle('sec',c[b.dataset.s]===b.dataset.v));
  $('not').value=c.not||'';
  const bitti=V.filter(x=>C[x.ad]&&C[x.ad].kose&&C[x.ad].kutu).length;
  $('say').textContent=`Plaka ${i+1} / ${V.length} · Biten: ${bitti}`;
}
document.querySelectorAll('button[data-s]').forEach(b=>b.onclick=()=>{const a=V[i].ad;C[a]=C[a]||{};C[a][b.dataset.s]=b.dataset.v;sakla();goster();});
$('not').oninput=()=>{const a=V[i].ad;C[a]=C[a]||{};C[a].not=$('not').value;sakla();};
$('onceki').onclick=()=>{if(i>0){i--;goster();window.scrollTo(0,0)}};
$('sonraki').onclick=()=>{if(i<V.length-1){i++;goster();window.scrollTo(0,0)}};
document.addEventListener('keydown',e=>{ if(e.target.id==='not') return;
  const m={'1':['kose','evet'],'2':['kose','hayir'],'3':['kutu','evet'],'4':['kutu','kismen'],'5':['kutu','hayir']}[e.key];
  if(m){const a=V[i].ad;C[a]=C[a]||{};C[a][m[0]]=m[1];sakla();goster();}
  if(e.key==='Enter') $('sonraki').click();});
$('csv').onclick=()=>{
  const q=s=>'"'+String(s||'').replace(/"/g,'""')+'"';
  const L=['dosya,kose_dogru,kutular_dogru,not'].concat(V.map(v=>{const c=C[v.ad]||{};return [q(v.ad),q(c.kose),q(c.kutu),q(c.not)].join(',')}));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+L.join('\n')],{type:'text/csv'}));a.download='h5_kontrol.csv';a.click();};
goster();
}
</script></body></html>"""
