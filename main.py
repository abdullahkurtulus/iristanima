"""Iris görüntü işleme ve deneysel doku benzerliği demosu.
Gerçek kimlik doğrulama, güvenilir biyometrik sistem veya CNN değildir.
"""
import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

OUTPUT = Path(__file__).resolve().parent / 'sonuclar'
OUTPUT.mkdir(exist_ok=True)


def dosya_sec(baslik):
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    yol = filedialog.askopenfilename(
        parent=root, title=baslik,
        filetypes=[('Goz fotograflari', '*.png *.jpg *.jpeg *.bmp')]
    )
    root.destroy()
    return yol


def resim_oku(path):
    ham = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(ham, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Resim okunamadi: ' + path)
    h, w = img.shape[:2]
    if max(h, w) > 900:
        oran = 900 / max(h, w)
        img = cv2.resize(img, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
    return img


def otomatik_sinir(img):
    """Merkez ROI'de koyu dairesel pupil; Hough ile iris adayı.
    Sonuç öneridir, elle görsel kontrol gerektirir.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    k = min(h, w)
    blur = cv2.GaussianBlur(gray, (7, 7), 2)
    x1, x2 = int(w*.30), int(w*.70)
    y1, y2 = int(h*.30), int(h*.70)
    roi = blur[y1:y2, x1:x2]
    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(int(otsu), 75)
    _, mask = cv2.threshold(roi, thr, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        a = cv2.contourArea(c)
        p = cv2.arcLength(c, True)
        if p < 1:
            continue
        (rx, ry), r = cv2.minEnclosingCircle(c)
        if not k*.025 < r < k*.18:
            continue
        circ = 4*np.pi*a/(p*p)
        if circ < .48:
            continue
        x, y = rx+x1, ry+y1
        centrality = np.hypot((x-w/2)/w, (y-h/2)/h)
        candidates.append((2*circ-3*centrality, x, y, r))
    if not candidates:
        return None
    _, px, py, pr = max(candidates, key=lambda t:t[0])
    minr = max(int(pr*2.0), int(k*.16))
    maxr = min(int(pr*6), int(k*.49))
    if minr >= maxr:
        return None
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(20, k//3),
        param1=100, param2=28, minRadius=minr, maxRadius=maxr
    )
    if circles is None:
        return None
    valid = []
    for ix, iy, ir in circles[0]:
        dist = np.hypot(ix-px, iy-py)
        if dist < pr*.8 and ir > pr*1.7:
            valid.append((dist, ix, iy, ir))
    if not valid:
        return None
    _, ix, iy, ir = min(valid, key=lambda t:t[0])
    return ((float(px),float(py),float(pr)), (float(ix),float(iy),float(ir)))


def sinir_ciz(img, pupil, iris, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.add_patch(plt.Circle((pupil[0], pupil[1]), pupil[2], fill=False, color='red', linewidth=2))
    ax.add_patch(plt.Circle((iris[0], iris[1]), iris[2], fill=False, color='lime', linewidth=2))
    ax.set_title(title)
    ax.axis('off')
    plt.tight_layout()
    return fig


def manuel_sinir(img, title):
    print('\n'+title+': 3 noktaya sirayla tiklayin:')
    print('  1) Siyah gozbebeginin MERKEZI')
    print('  2) Gozbebeginin SAG KENARI')
    print('  3) Renkli irisin SAG DIS KENARI')
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title('Sirayla 3 noktaya tiklayin: merkez, pupil kenari, iris kenari')
    ax.axis('off')
    plt.tight_layout()
    coords = plt.ginput(3, timeout=0, show_clicks=True)
    plt.close(fig)
    if len(coords) != 3:
        raise RuntimeError('Uc tiklama yapilmadi.')
    px, py = coords[0]
    pr = float(np.hypot(coords[1][0]-px, coords[1][1]-py))
    ir = float(np.hypot(coords[2][0]-px, coords[2][1]-py))
    if not (pr >= 5 and ir > pr*1.4):
        raise ValueError('Secilen yaricaplar uygun degil. Tekrar deneyin.')
    return ((px,py,pr), (px,py,ir))


def sinir_belirle(img, title):
    method = input('\n'+title+' icin otomatik [A] veya manuel [M] (onerilen M): ').strip().upper()
    bounds = None
    if method == 'A':
        bounds = otomatik_sinir(img)
        if bounds is None:
            print('Otomatik tespit basarisiz; manuel secime geciliyor.')
        else:
            fig = sinir_ciz(img, *bounds, title+' - otomatik ONERI')
            plt.show(block=True)
            plt.close(fig)
            reply = input('Her iki daire dogru mu? [E/H]: ').strip().upper()
            if reply != 'E':
                bounds = None
    if bounds is None:
        bounds = manuel_sinir(img, title)
        method_name = 'Manuel'
    else:
        method_name = 'Otomatik (gorsel onayli)'
    return (*bounds, method_name)


def normalize_iris(img, pupil, iris, radial=64, angular=360):
    """Rubber-sheet benzeri polar remap. Kirpik/yansima maskesi eklenmedi."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    theta = np.linspace(0, 2*np.pi, angular, endpoint=False, dtype=np.float32)[None,:]
    rho = np.linspace(0.03, .97, radial, dtype=np.float32)[:,None]
    xp, yp, rp = pupil
    xi, yi, ri = iris
    # Dairelerin merkezleri farklı olabilir; her açıda radyal iç/dış noktayı enterpole et
    inner_x = xp + rp*np.cos(theta)
    inner_y = yp + rp*np.sin(theta)
    outer_x = xi + ri*np.cos(theta)
    outer_y = yi + ri*np.sin(theta)
    map_x = ((1-rho)*inner_x + rho*outer_x).astype(np.float32)
    map_y = ((1-rho)*inner_y + rho*outer_y).astype(np.float32)
    normalized = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return normalized


def gabor_features(normalized):
    """Dört yönlü Gabor yanıtından demonstrasyon amaçlı öznitelik dizisi."""
    im = cv2.equalizeHist(normalized).astype(np.float32)/255.0
    responses = []
    for theta in (0, np.pi/4, np.pi/2, 3*np.pi/4):
        kernel = cv2.getGaborKernel((21,21), 3.5, theta, 8.0, 0.5, 0, cv2.CV_32F)
        kernel = kernel - kernel.mean()
        kernel = kernel / (np.linalg.norm(kernel)+1e-8)
        resp = cv2.filter2D(im, cv2.CV_32F, kernel)
        # Agregasyon: 8x45 patch başına ortalama mutlak yanıt
        pooled = cv2.resize(np.abs(resp), (45,8), interpolation=cv2.INTER_AREA)
        responses.append(pooled)
    feat = np.stack(responses, axis=0).astype(np.float32)
    # Her filtreyi ayrı normalize ederek kontrast farklarını sınırla
    feat = (feat - feat.mean(axis=(1,2),keepdims=True)) / (
        feat.std(axis=(1,2),keepdims=True)+1e-6)
    return feat


def similarity(a, b):
    """Küçük açısal kaymaları dene; kosinüs benzerliği hesapla."""
    best = -1.0
    best_shift = None
    av = a.ravel()
    for shift in range(-3,4):
        bv = np.roll(b, shift, axis=2).ravel()
        sim = float(np.dot(av,bv)/(np.linalg.norm(av)*np.linalg.norm(bv)+1e-8))
        if sim > best:
            best, best_shift = sim, shift
    return best, best_shift


def save_results(img, pupil, iris, normalized, feat, idx, method):
    overlay = img.copy()
    for circ, color in ((pupil,(0,0,255)), (iris,(0,255,0))):
        x,y,r = (int(round(z)) for z in circ)
        cv2.circle(overlay,(x,y),r,color,2)
    cv2.imwrite(str(OUTPUT/f'goz_{idx}_sinirlar.png'), overlay)
    cv2.imwrite(str(OUTPUT/f'goz_{idx}_normalize.png'), normalized)
    cv2.imwrite(str(OUTPUT/f'goz_{idx}_gabor.png'), cv2.normalize(
        feat[0],None,0,255,cv2.NORM_MINMAX).astype(np.uint8))
    return overlay


def main():
    print('IRIS GORUNTU ISLEME VE DENEYSEL BENZERLIK DEMOSU')
    print('Not: Bu program guvenilir kimlik dogrulama sistemi degildir.')
    files = [dosya_sec('1. goz fotografini secin'), dosya_sec('2. goz fotografini secin')]
    if not all(files):
        print('Iki fotograf secilmedigi icin iptal edildi.')
        return
    imgs, bounds, methods, normalized, feats, overlays = [], [], [], [], [], []
    for i, filename in enumerate(files,1):
        img = resim_oku(filename)
        pupil, iris, method = sinir_belirle(img, f'Goz {i}')
        norm = normalize_iris(img,pupil,iris)
        feat = gabor_features(norm)
        overlay = save_results(img,pupil,iris,norm,feat,i,method)
        imgs.append(img)
        bounds.append((pupil,iris))
        methods.append(method)
        normalized.append(norm)
        feats.append(feat)
        overlays.append(overlay)
        print(f'Goz {i}: {method}, pupil={tuple(round(v,1) for v in pupil)}, '
              f'iris={tuple(round(v,1) for v in iris)}')
    sim, shift = similarity(feats[0],feats[1])
    print(f'\nDeneysel Gabor doku benzerlik puani: {sim:.3f} (kosinus, -1 ile 1 arasi)')
    print(f'En iyi acisal kaydirma: {shift} blok')
    print('UYARI: Esik kalibrasyonu olmadigindan ayni/farkli kisi karari verilmez.')
    fig, axs = plt.subplots(2,3,figsize=(15,9))
    for i in range(2):
        axs[i,0].imshow(cv2.cvtColor(overlays[i],cv2.COLOR_BGR2RGB))
        axs[i,0].set_title(f'Goz {i+1} sinirlar ({methods[i]})')
        axs[i,1].imshow(normalized[i],cmap='gray',aspect='auto')
        axs[i,1].set_title(f'Goz {i+1} normalize iris')
        axs[i,2].imshow(feats[i][0],cmap='gray',aspect='auto')
        axs[i,2].set_title(f'Goz {i+1} Gabor ozellik (0 derece)')
        for ax in axs[i]: ax.axis('off')
    fig.suptitle(f'Deneysel Gabor benzerligi: {sim:.3f} | Kimlik karari DEGIL',fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT/'karsilastirma.png',dpi=160,bbox_inches='tight')
    plt.show()
    print('\nKaydedilen ciktilar:', OUTPUT)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('HATA:', exc)
        raise
