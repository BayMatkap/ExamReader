# Mimari

Bir sınavın tekrar kullanılan iki girdisi vardır. Şablon boş sayfanın geometrisini, cevap anahtarı ise pedagojik değerlendirmeyi tanımlar. Bir öğrencinin kâğıdı, şablonun dondurulmuş kopyasıyla birlikte ayrı bir UUID altında işlenir. Dizin taşındığında görüntü bağlantıları korunur.

```text
Boş sayfalar + layout.json → template → şablon + kontrol görüntüleri
Öğrenci sayfaları + şablon → align → alignment.json + hizalanmış sayfalar
alignment.json + şablon → segment → segments.json + cevap görüntüleri
segments.json + görüntüler → recognize → readings.json
readings.json + answer-key.json → grade → result.json
readings.json + result.json + öğretmen referansı → evaluate → metrics.json
```

## Modül sınırları

OpenAI uyumlu tanıma ve puanlama adaptörleri aynı Chat Completions taşımasını kullanır. Tanıma cevap kırpımlarını ve şablonda tanımlıysa boş sayfadan alınan basılı soru kırpımlarını alır. Soru bağlamı yalnızca görüntüde karşılığı olan okuma seçeneklerini ayırt etmek için kullanılır. Puanlama transkripsiyon ve rubriği alır.

OpenAI uyumlu puanlama adaptörü metin ve rubriği Chat Completions üzerinden gönderir. Puan sınırları ve inceleme kuralları ortak `grading` katmanında uygulanır.

Deneysel Antigravity CLI adaptörü her görsel okuma isteğinde ayrı bir `agy acp` süreci açar. PNG verilerini görsel ek olarak iletir ve yanıtı ilgili tanıma katmanına verir. Örnek yapılandırma puanlamayı Deploy üzerinden DeepSeek'e gönderir.

Masaüstünde bir kamera oturumu bir sınava, her çalışma bir öğrenciye aittir. `camera` Windows cihazlarını listeler ve seçilen cihazın son karesini ayrı iş parçacığında tutar. `camera_view` elle çekilen boş sayfaları oturumun kendi geçici dizininde hazırlar. `page_regions` her cevap bölgesini sayfasına bağlar. `region_editor` onaylanan kutuları şablon piksel koordinatlarında teslim eder. Aynı sorunun devamları sayfa sırasıyla tanınır.

OpenCV ilk kareyi alamazsa DirectShow cihazı, adı benzersizse ve FFmpeg `PATH` üzerindeyse FFmpeg ile yeniden açılır. Görüntüler bellek üzerinden aktarılır. Kamera kapandığında FFmpeg süreci sonlandırılır.

İlk sayfadaki öğrenci bilgileri kutusu cevaplardan ayrı doğrulanır. Hizalamadan sonra `identity` sadece bu kutuyu seçilen görsel sağlayıcıya bağımsız bir istekle gönderir. Alanlar ve kaynak kırpımı çalışma dizininde tutulur. Tanıma ve notlandırma kimlik belgesine erişmez. `student_list` mevcut çalışma belgelerini okuyarak öğrenci ve soru durumlarını sunar.

| Kaynak | Sorumluluk | Bağımlılık sınırı |
|---|---|---|
| capture.py | Dosyadan renkli görüntü okur, PNG yazar | OpenCV, NumPy, dosya yolu |
| preprocessing.py | ORB eşleşmeleri ve RANSAC ile öğrenci → şablon homografisi hesaplar | Görüntü dizileri alır, dosya sistemi veya soru bilgisi kullanmaz |
| segmentation.py | Bölge görünürlüğünü denetler, kırpar, şablon önizlemesi çizer | Şablon geometrisi ve görüntü dizileri |
| layout_detection.py | Boş sayfalarda basılı çerçeve ve çizgilerden soru-cevap bölgesi önerir ve inceleme çıktısı üretir | OpenCV görüntü dizileri ve Layout modelleri. Python arayüzünden çağrılır. |
| recognition.py | Görüntü özetini denetler, sıralı görüntüleri tanımaya gönderir, tereddütleri kaynağa bağlar | RecognitionProvider, Audit, Crops |
| grading.py | Rubrik ile transkripsiyonu puanlatır, ölçüt sınırlarını denetler, inceleme kararı verir | GradingProvider, Audit, Reading, Rubric |
| providers/ | İki bağımsız protokol, geçici olarak iki protokolü uygulayan tek fixture adaptörü ve seçim işlevi | Veri modelleri ve açık sağlayıcı ayarları |
| schemas.py | Pydantic v2 sınır ve dosya modelleri | Diğer proje modüllerini içe aktarmaz |
| pipeline.py | Aşamaların dosyalarını hazırlar, koşuları ayırır, çıktıları yayımlar | CLI üzerinden veya Python fonksiyonu olarak çağrılır |
| evaluation.py | Metin düzenleme uzaklığını ve öğretmen puanı farklarını hesaplar | Doğrulanmış kayıtları alır, sağlayıcı çağırmaz |
| config.py, storage.py, telemetry.py | TOML, güvenli yol çözümü, aşama dizinleri, olaylar ve ölçümler | Her çağrının ayarları açık parametredir |
| cli.py | Komut ve dosya argümanlarını çözümler | İş kuralları ilgili modülde kalır |

## Hizalama ve başarısızlıklar

Kamerada her çekim ayrı bir yerel iş parçacığında doğrulanır. `page_alignment` kenarlar ve farklı parlaklık eşiklerinden dörtgen adayları çıkarır. Şablonu ve çekimi perspektif dönüşümüyle ortak bir sayfa düzlemine taşır. Cevap ve kimlik alanlarını şablonda maskeler. SIFT eşleşmeleri ve RANSAC ile kalan kaymayı ve yönü hesaplar. Destek noktalarının sayfaya yayılımını, köşe tutarlılığını ve basılı ayrıntıların örtüşmesini denetler. Alanların kaynak görüntüde kalması gerekir. Başarısız çekim sayfa sırasını ilerletmez.

Kabul edilen her çekimin dönüşümü o çekimin benzersiz yoluna bağlanır. Öğretmen onayından sonra `pipeline.align` özgün görüntüyü bu matrisle şablon boyutuna dönüştürür. Dosya akışı da görünür sayfa sınırları için aynı yöntemi kullanır. Kenarsız eski şablon ve benzer boyutlu dijital taramalarda önceki ORB yolu desteklenir. Eşikler pilot değerleridir. Aynı baskıya sahip sayfaların sırasını öğretmen kontrol eder.

Yetersiz hizalama o sayfaya bağlı soruları incelemeye taşır. Başka sayfadaki bağımsız sorular devam eder. Başarılı hizalamada bile kaynak fotoğrafın dışında kalan cevap dikdörtgeni kesilmez. Bir sorudaki bölgelerden biri eksikse yalnızca görülen parçaya dayanarak puan üretilmez.

## Koşu ve aşama sınırları

`template`, `align`, `segment`, `recognize` ve `grade` çıktılarını geçici dizinde tamamlar, ardından hedef dizine taşır. Var olan çıktı üzerine yazılmaz. Bir sonraki aşama başarısızsa önceki tamamlanan aşamalar incelenebilir. Düzeltmeden sonra eksik aşamayı bağımsız çalıştırın. Tam tekrar için yeni kâğıt dizini, yalnızca yeniden puanlama için aynı kâğıt altında yeni bir puanlama dizini kullanın.

Sağlayıcı zaman aşımı adaptörün taşıma katmanında uygulanır. Merkezi çağrı katmanı zaman aşımı, bağlantı hatası ve doğrulama hatasında yapılandırılmış sayıda yeniden dener. Kalıcı sağlayıcı hatasında doğrudan incelemeye geçer. Dosya bozulması, geçersiz şablon veya eşleşmeyen anahtar komutu durdurur. İnceleme gerektiren bir soru geçerli bir sonuç olduğundan komut bu durumda başarılı tamamlanabilir.

## Entegrasyon ve deney

CLI, detect komutuyla bölge önerilerini, report komutuyla evaluation_report.py üzerinden koşu ve soru düzeyindeki ölçümleri yayımlar. Tanıma ve puanlama fabrikaları kendi ayarlarına göre mock veya Gemini adaptörü kurar. Bir öğrencinin transkripsiyonuna başka bir koşunun öğretmen referansı bağlanırsa toplu rapor durur. Sentetik ve gerçek pilot akışı PILOT.md belgesindedir.
Masaüstünde `camera_session` şablonu, cevap anahtarını ve sağlayıcı ayarlarını oturum başında sabitler. Öğretmen onayında kâğıt sıra numarası, çalışma UUID'si, sıralı görüntü yolları ve elle girilen alanlar aynı işe bağlanır. En çok iki iş aynı anda CLI ile ortak aşamalardan geçer. Hizalama bu UUID'yi çalışma belgesine yazar. Tk iş parçacığı kuyruk olaylarını UUID ile ilgili satıra uygular. Kimlik kaydı yayımlandıktan sonra bu kaydı öğretmen düzenleyebilir.

Çekim bitince kamera kapanır ve bekleyen işler sürer. Oturum kapatılınca geçici şablon ve çekimler temizlenir. Her öğrencinin çalışma dizini kendi şablon kopyasını ve özgün sayfalarını korur. `viewer` bu çalışmaları gösterir. `live_view` dosyadan işlem yapan Python çağrılarını destekler.

