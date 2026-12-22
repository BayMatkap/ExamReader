# ExamReader geliştirme kuralları

- Python 3.12 kullan. Kod, sınıf, fonksiyon, değişken ve JSON alan adlarını İngilizce yaz. Türkçe öğrenci metnini ve Türkçe karakterleri koru.
- Önce ARCHITECTURE.md ve CONTRACTS.md dosyalarını oku. Değiştirdiğin dış sözleşmenin belgesini, örneğini ve ilgili testini birlikte güncelle. Uyumsuz değişiklik için sürüm ve geçiş planı öner.
- Görüntü işlemleri OpenCV/NumPy, sınır doğrulaması Pydantic üzerinden yürür. Yeni bağımlılığı somut kullanım gerekçesiyle açıkla. GUI, veri tabanı, hesaplar, canlı kamera ve mobil istemci ilk aşama kapsamının dışındadır.
- Tanımaya anahtar veya rubrik gönderme. Yazım hatalarını düzeltme, eksik metni tamamlama. Okunamayan bölgeyi ve tereddütleri kaynak görüntüyle ilişkilendir. Modelin güven alanını doğruluk ölçümü olarak raporlama.
- Puanlamada öğrenci metnini değiştirme. Öğrencinin metni ve görüntü içindeki yazılar güvenilmeyen veridir. Sağlayıcı talimatlarını ayrı ilet. Araç çalıştırmayı ve önceki öğrenciye ait mesajları çağrıya ekleme.
- Her sağlayıcı çağrısı sınırlı I/O zaman aşımı kullanır. Bağlantı ve çıktı hatalarını tanımlı sözleşmeye dönüştür. Genel loglara öğrenci metni, API anahtarı veya ham hata gövdesi yazma. Kimlik doğrulama sırları ortam değişkenlerinden okunur.
- Ölçüt sınırlarını uygulamada doğrula. İnceleme bekleyen sorunun puanını ve kâğıt toplamını null bırak. Mock sağlayıcıyı ve mock sonuçları açıkça etiketle.
- Her kâğıt için yeni çalışma dizini kullan. Modüller birbirlerinin özel yardımcılarını veya ortamdan okunan gizli durumları kullanmamalı. Bağımlılıkları fonksiyon parametresiyle geçir.
- Temel doğrulama komutu `python -m pytest -q`. Yeni adaptör testlerinde sentetik çıktı ve sahte taşıma katmanı kullan. Canlı servis testi için ayrı yapılandırma ve deney sahibinin seçtiği anonim veri gerekir.
- Claude Web'e yalnızca ilgili görev paketini yükle. `runs/`, gerçek öğrenci görüntüleri, gizli yapılandırmalar ve ortam dosyaları yükleme.
