# İris tanıma ve doku benzerliği

İki göz fotoğrafında göz bebeğinin ve irisin sınırlarını seçip iris dokularını karşılaştıran Python uygulaması. Çıktı, iki görüntüye ait deneysel kosinüs benzerliği ve işlem aşamalarının görsel özetidir.

## Windows üzerinde çalıştırma

ZIP dosyasını bir klasöre çıkarın. VS Code ile bu klasörü açıp **Terminal → Yeni Terminal** seçin. Python 3 ve Tkinter içeren masaüstü kurulumu gerekir.

```powershell
python -m pip install -r requirements.txt
python main.py
```

Windows Python başlatıcısını kullanıyorsanız iki komutta da `python` yerine `py` yazabilirsiniz.

## Kullanım

1. Açılan iki dosya penceresinde sırasıyla birer JPG, JPEG, PNG veya BMP göz fotoğrafı seçin.
2. Terminalde her fotoğraf için M (manuel) veya A (otomatik öneri) yazıp Enter'a basın.
3. Manuel seçimde sırasıyla göz bebeğinin merkezine, göz bebeğinin sağ kenarına ve renkli irisin sağ dış kenarına tıklayın.
4. Otomatik seçimde kırmızı (göz bebeği) ve yeşil (iris) daireleri inceleyin. Görseli kapatıp iki sınır da doğruysa E, düzeltmek istiyorsanız H yazın. Aday bulunamazsa manuel seçim açılır.
5. Sonuç penceresinin her satırı bir gözü gösterir. Solda sınırlar, ortada normalleştirilmiş şerit, sağda 0° yönüne ait özet Gabor özellikleri yer alır. Terminalde puan ve en iyi kaydırma gösterilir.
6. Birleşik çıktı `sonuclar/karsilastirma.png` dosyasına kaydedilir. Yeni bir denemeden önce saklamak istediğiniz sonuçları başka klasöre kopyalayın.

## Teknik ayrıntılar

- `resim_oku` fotoğrafı okur, uzun kenar 900 pikseli aşıyorsa en-boy oranını koruyarak küçültür.
- `otomatik_sinir` gri görüntüye 7 × 7 Gaussian Blur uygular. Merkez bölgedeki koyu ve dairesel konturlardan pupil adayı seçilir. HoughCircles ile dış iris sınırı aranır ve adayın pupil merkezine yakınlığı kontrol edilir.
- `normalize_iris` gri görüntünün iç ve dış çemberleri arasını 64 satır ve 360 açısal sütunda örnekler. cv2.remap doğrusal enterpolasyon kullanır.
- `gabor_features` histogram eşitlemesinden sonra 0°, 45°, 90° ve 135° yönlerinde 21 × 21 çekirdekler uygular. Her mutlak yanıt 8 × 45 hücreye indirgenir ve kendi ortalaması ile standart sapmasına göre standartlaştırılır.
- `similarity` ikinci özellik dizisini açısal eksende −3 ile +3 blok arasında kaydırır. Yedi kosinüs benzerliğinin en büyüğünü seçer.
- `save_results` iki gözün sınırlarını, normalize şeritlerini ve ilk yönün özellik görüntülerini PNG biçiminde yazar.

## Sonucu yorumlama

Sunumdaki iki örnek için raporlanan değer 0,113'tür. Fotoğraflar veya seçilen sınırlar değişince puan değişebilir. Kalibre edilmiş karar eşiği ve doğrulama veri seti bulunmadığı için puandan kimlik ya da doğruluk yüzdesi çıkarılamaz. Göz kapağı, kirpik, filigran ve parlama sonuçları etkileyebilir. Bu sürüm klasik görüntü işleme kullanır. CNN gelecekte incelenebilecek bir seçenektir.

## Sorun giderme

`ModuleNotFoundError` alırsanız paketleri programı çalıştırdığınız Python yorumlayıcısıyla kurun. Üç tıklama tamamlanmadığında veya dış yarıçap çok küçük seçildiğinde uygulamayı yeniden başlatıp seçimleri tekrarlayın. Sonuç PNG'leri eksikse projeyi kısa, yazılabilir bir klasöre (örneğin C:\iris) çıkarın.

