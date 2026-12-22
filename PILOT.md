# Yerel sınav deneyi

## Sentetik prova

README'deki kurulum ve örnek üretiminden sonra PowerShell 7 ile proje kökünde çalıştırın. Tüm çıktı dizinleri yeni olmalıdır. Görüntü özetine bağlı mock örnek, elle hazırlanmış examples/synthetic/layout.json ile üretilmiştir. Otomatik öneriyi ayrı inceleyin.

```powershell
$cli = ".\.venv\Scripts\examreader.exe"
& $cli detect --exam-id fen-demo --pages examples/generated/blank.png --out runs/prova-oneri
& $cli template --layout examples/synthetic/layout.json --pages examples/generated/blank.png --out runs/prova-form
& $cli run --template runs/prova-form --pages examples/generated/student.png --key examples/synthetic/answer-key.json --config examples/mock.toml --out runs/prova-kagit
$ref = Get-Content examples/reference.json -Raw -Encoding utf8 | ConvertFrom-Json
$ref | Add-Member run_id (Get-Content runs/prova-kagit/alignment.json -Raw | ConvertFrom-Json).run_id
$ref | ConvertTo-Json -Depth 10 | Set-Content runs/prova-kagit/reference.json -Encoding utf8NoBOM
& $cli report --paper runs/prova-kagit runs/prova-kagit/reference.json --out runs/prova-rapor
```

Beklenen sonuç iki sorudan birinde kesin puan, diğerinde incelemedir. Raporun CER kesri 10/17, WER kesri 1/4 ve karşılaştırılabilen tek puanın mutlak hatası 0'dır.

## Anonim gerçek kâğıtlar

1. Deney sahibinin kullanıma ve seçilen servise gönderime izin verdiği anonim PNG/JPEG sayfalarını yerelde hazırlayın. Öğretmen, referans transkripsiyonları ve puanları model çıktılarını görmeden hazırlamalı. Her kâğıt ve referans dosyasını aynı anonim kodla eşleyin.
2. Boş sayfalarla `detect` çalıştırın. `proposal.json` ve `review-N.png` üzerinde istem ve cevap eşleşmelerini kontrol edin. Sorun bulunan formda adayları kullanarak Layout'u elle tamamlayın. Onaylı Layout ile `template` çalıştırın. Cevap anahtarının soru kimliklerini ve ölçüt toplamlarını kontrol edin.
3. Her kâğıt için ayrı dizine `align`, sonra `segment` çalıştırın. Hizalama hatalarını, kırpılan yanıtın eksik olup olmadığını ve anonimliği kontrol edin. Okunamayan ve eksik bölgeleri deney kayıtlarında sayın.
4. examples/gemini.toml tanıma ve puanlama için seçilen gemini-3.8-flash modelini kullanır. İki ayar bağımsızdır. API anahtarı yerelde GEMINI_API_KEY ortam değişkeninden okunur. Ham kayıt seçeneği varsayılan kapalıdır.
5. Onaylı kâğıdın dizinini ve ayar dosyasını `recognize --run ... --config ...` ve `grade --run ... --key ... --config ...` komutlarına verin. İkinci aşama cevap anahtarını ve transkripsiyonu seçili puanlama servisine gönderir.
6. Anonim kodu kontrol ettikten sonra ilgili alignment.json içindeki run_id değerini o öğrencinin Reference dosyasına yazın. `report --paper RUN1 REF1 --paper RUN2 REF2 --out YENI_DIZIN` ile raporlayın. Her çift varsayılan grading/result.json sonucunu kullanır. Ayrı deney koşulları ve farklı model çiftleri için ayrı rapor üretin.

## Sonuç raporu

report.json içindeki overall, questions ve operations alanlarını kullanın. Metin doğruluğunu CER/WER ile, puan farkını MAE ve model eksi öğretmen yönündeki ortalama farkla bildirin. Paydaları, eksik çiftleri ve incelemeye giden soru oranını birlikte verin. İşlem süreleri aşama bazında saniyedir. Token ve maliyet toplamlarında reported_attempts kapsamını attempts ile karşılaştırın. Eksik bildirimlerde toplam yalnızca bilinen kullanımı kapsar. Gerçek veri için ayrıca incelenen sayfa sayısını, hizalanamayan sayfaları, yanlış kırpmaları ve öğretmenin inceleme sonrası kararlarını kaydedin.
