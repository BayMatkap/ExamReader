# ExamReader

[Algoritma şeması](ALGORITHM.md)

## Masaüstünde sınav inceleme

Windows'ta ilk kurulum için proje kökündeki `kurulum.bat` dosyasına çift tıklayın. Kurulum, gerekirse WinGet ile Python 3.12'yi yükler ve proje bağımlılıklarını `.venv` içine kurar. Paketleri indirmek için internet bağlantısı gerekir. Başka bilgisayardan taşınmış ve çalışmayan bir `.venv` varsa kurulum onu `.venv-eski-*` adıyla saklar.

Kurulum tamamlanınca `run.bat` dosyasına çift tıklayın. Canlı servis kullanıyorsanız gereken API anahtarlarını yeni bilgisayarda Windows kullanıcı ortam değişkenleri olarak tanımlayın. Başlatıcı, Windows'ta kayıtlı Gemini ve Deploy anahtarlarını her açılışta okur. Windows'a özel `cv2-enumerate-cameras` paketi, kamera adlarını ve OpenCV cihaz numaralarını görüntü akışını başlatmadan listeler.

Gemini ile el yazısı tanıma ve Deploy DeepSeek ile puanlama için **Sağlayıcı ayarları** alanında `examples/deploy-deepseek.toml` seçin. Bu yapılandırma `GEMINI_API_KEY` ve `DEPLOY_API_KEY` ortam değişkenlerini okur.

Okuma ve puanlamanın ikisini de Deploy DeepSeek ile denemek için `examples/deploy-deepseek-full.toml` seçin. Bu dosya yalnızca `DEPLOY_API_KEY` kullanır.

Antigravity CLI ile görsel okuma ve Deploy DeepSeek ile puanlama için **Sağlayıcı ayarları** alanında `examples/antigravity-cli.toml` seçin. İlk kullanımda PowerShell'de `agy login` ile Google hesabınıza giriş yapın. Puanlama `DEPLOY_API_KEY` ortam değişkenini kullanır. Antigravity CLI kendi oturum kayıtlarını tutabildiği için bu deneysel seçeneği anonim veya sentetik kâğıtlarla kullanın. [Antigravity ACP dokümantasyonu](https://antigravity.google/docs/cli/acp/)

PowerShell'de `.\.venv\Scripts\python.exe -m examreader view` komutuyla pencereyi açın. **Kâğıt klasörü aç** ile alignment.json içeren klasörü seçin. İsterseniz komuta `--run runs/photo-pilot/paper-flash-lite` ekleyerek kaydedilmiş pilotu doğrudan açabilirsiniz.

### Kamerayla bir sınıfı okutma

Boş ve dolu sayfaları tek tek, dört köşesi görünür ve çevresinde biraz boşluk kalacak biçimde çekin. Kâğıdın kenarlarıyla kontrast oluşturan düz bir zemin kullanın. Her çekimin ardından uygulama sayfayı yerel olarak kontrol eder. Hata çıkarsa ekrandaki nedene göre yalnızca o sayfayı yeniden çekin. Başarısız bir değiştirme denemesinde önceki geçerli görüntü korunur.

Alan önerileri varsayılan olarak yereldir. **Boş sayfaları alan önerisi için seçili modele gönder** seçeneğini açarsanız **Alanları tanıt** boş form görüntülerini tanıma sağlayıcısına göndererek cevap ve kimlik kutularını önerir. Alan tespitinin durumunu ve hata kodlarını `runs/alanlar-*.log` dosyasından izleyebilirsiniz. Öğrencinin kimlik bilgileri ve cevapları kâğıt onayından sonra okunur.

1. **Yeni kâğıt işle** ile oturumu açın. Windows'un gördüğü kamerayı seçip **Kamerayı aç** düğmesine basın. Aynı kamera iki bağlantı yöntemiyle görünebilir. Bağlantı kesilirse **Yenile** ile cihazı yeniden seçin.
2. Cevap anahtarını, sağlayıcı TOML dosyasını ve kimlik yöntemini seçin. Boş sınavın her sayfasını sırayla gösterip **Çek** düğmesine basın. Her çekimde sayfanın tamamının net göründüğünü kontrol edin.
3. **Alanları tanıt** ile sayfa ve soru seçip cevap kutularını çizin. Devam eden soru için diğer sayfada aynı soruyu seçin. **Otomatik kimlik okuma** kullanıyorsanız ilk sayfada ad soyad, sınıf ve numarayı kapsayan **Öğrenci bilgileri** kutusunu işaretleyin. Alanları onayladığınızda bu oturumun sayfa sırası ve sayısı belirlenir.
4. Her öğrenci için sayfaları aynı sırada çekin. Listeden bir sayfa seçip **Seçili sayfayı yeniden çek** ile yalnızca o görüntüyü değiştirin. **Elle giriş** modunda ad soyad, sınıf ve numarayı yazın. **Öğrenciyi tamamla** ile onaylayıp sıradaki öğrenciye geçin.
5. Otomatik okuma, onaylanan kâğıdın satırındaki boş kimlik alanlarını doldurur. Kimlik eksikse okuma ve puanlama devam eder. Satırı seçip **Kimliği düzenle** ile bilgileri düzeltebilirsiniz. **Çekimi bitir** kamerayı kapatır. Aynı ekranda kalan işlemleri izleyip **Kâğıdı aç** ile sonuçları inceleyin.

Unity Video Capture gibi bazı DirectShow cihazlarında OpenCV ilk kareyi alamazsa uygulama cihazı FFmpeg ile yeniden açar. Bu bağlantı için DirectShow destekli `ffmpeg.exe` Windows `PATH` üzerinde olmalıdır.

**Öğrenci sonuçları** ekranında bir satıra çift tıklayarak kâğıdı açın. **Kimliği kontrol et** ilk sayfanın kırpımını ve düzeltilebilir alanları gösterir. Model okuma güveni, değer bildiren soruların ortalamasıdır. Örneğin **%87,1 (2/3)** üç sorunun ikisinden güven değeri geldiğini gösterir. Net okuma ve puanlama sütunları tamamlanan soru sayılarını gösterir. Gerçek transkripsiyon doğruluğu için öğretmen referansıyla CER/WER karşılaştırması kullanılır.

Soru ve görüntü menülerinden orijinal fotoğrafı, boş formu, hizalanmış sayfayı, bölge sınırlarını ve kesilmiş cevapları inceleyebilirsiniz. Sağ panelde transkripsiyon, ölçüt puanları, gerekçeler ve soru bazında işlem kayıtları bulunur. Önceki bir çalışmayı açmak kayıtlı sonuçları gösterir.

Türkçe açık uçlu sınavlar için Python 3.12 araştırma prototipi. OpenCV sayfaları hizalar ve cevap bölgelerini çıkarır. Öğretmen bölgeleri elle tanımlayabilir veya otomatik öneriyi inceleyebilir. Sentetik örnek kayıtlı yanıtlar döndüren `mock/fixture-v1` sağlayıcısını kullanır.

Şablon önerisi için `detect`, birden fazla kâğıdı soru bazında karşılaştırmak için `report` kullanılabilir. Tanıma ve puanlamada her aşama ayrı olarak mock veya Gemini seçebilir. [Sentetik prova ve gerçek pilot adımları](PILOT.md).

## Windows / PowerShell ile ilk çalışma

Proje kökünde çalıştırın. Hazırlanmış çalışma alanında `.venv` ve `examples/generated` varsa ilk üç kurulum komutunu ve örnek üretim komutunu atlayabilirsiniz. Her çıktı dizini yeni olmalıdır.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe examples/make_demo.py
$cli = ".\.venv\Scripts\examreader.exe"
& $cli template --layout examples/synthetic/layout.json --pages examples/generated/blank.png --out runs/ilk-sablon
& $cli run --template runs/ilk-sablon --pages examples/generated/student.png --key examples/synthetic/answer-key.json --config examples/mock.toml --out runs/ilk-kagit
& $cli evaluate --run runs/ilk-kagit --reference examples/reference.json --out runs/ilk-olcum
Get-Content runs/ilk-kagit/grading/result.json -Encoding utf8
.\.venv\Scripts\python.exe -m pytest -q
```

Aynı akışı ayrı aşamalarla çalıştırmak için önce şablonu oluşturun. Önceden kaydedilmiş transkripsiyon üzerinde yeni bir puanlama denemesi yapmak için yalnızca `grade` komutunu ve yeni bir `--out` dizinini kullanın.

```powershell
& $cli align --template runs/ilk-sablon --pages examples/generated/student.png --out runs/ikinci-kagit
& $cli segment --run runs/ikinci-kagit
& $cli recognize --run runs/ikinci-kagit --config examples/mock.toml
& $cli grade --run runs/ikinci-kagit --key examples/synthetic/answer-key.json --config examples/mock.toml
& $cli grade --run runs/ikinci-kagit --key examples/synthetic/answer-key.json --config examples/mock.toml --out runs/ikinci-kagit/ikinci-puanlama
```

Beklenen sentetik sonuçta ilk soru **2,5 / 4**, ikinci soru **öğretmen incelemesinde**, toplam puan **null** olur. `examples/reference.json` ikinci sorunun sentetik gerçek metnini içerir. Metrikler mock çıktısıyla hesaplandığından gerçek bir HTR modelinin başarısını ölçmez.

## Anonim bir sınavı deneme

1. Her boş sayfayı ayrı bir PNG/JPEG olarak hazırlayın. `examples/synthetic/layout.json` üzerinden bir kopya oluşturun. Boş görüntünün gerçek genişlik ve yüksekliğini girin. Soru ve cevap dikdörtgenlerini piksel cinsinden belirtin.
2. `template` komutuna boş sayfaları `--pages sayfa1.png sayfa2.png` şeklinde, JSON sırasıyla verin. Üretilen `preview-*.png` dosyalarında soru ve cevap bölgelerini kontrol edin.
3. `align` komutuna aynı sırayla tek öğrencinin sayfalarını verin. `alignment.json` içindeki hata alanlarını ve hizalanmış görüntüleri inceleyin. `segment` sonrası `segments/crop-*.png` dosyalarının cevabın tamamını içerdiğini kontrol edin.
4. Gemini ile tanıma ve puanlama ayarları için PILOT.md belgesini izleyin. Mock yalnızca fixture ile eşleşen görüntüleri işler. Okunamayan metin veya sağlayıcı hatası inceleme kaydına dönüşür.

## Çıktılar ve gizlilik

Soru kimliği üzerinden `grading/result.json` → `recognition/readings.json` → `segments/crop-*.png` zincirini izleyin. Bölgenin sayfa kimliği sizi `alignment.json` içindeki orijinal öğrenci sayfasına götürür. Çalışma dizininin tamamı öğrenci verisi içerebilir. Genel log ve olay kayıtları cevap metni içermez. Çalışma dizini erişimini ve saklama süresini deneyi yürüten kişi yönetir. Yerel dosyalar şifrelenmez. İlk testlerde yalnızca anonim veya sentetik veri kullanın.

`examples/mock.toml` iki aşama için ayrı sağlayıcı ve model seçer. `save_raw = true` ham yanıtların çalışma dizininde saklanmasını açar. Üretici her çalıştırıldığı ortamda kırpma özetlerini yeniden hesaplar. OpenCV değiştiğinde yeni bir örnek klasörü üretip TOML içindeki fixture yolunu güncelleyin.

[Mimari](ARCHITECTURE.md) · [Sözleşmeler](CONTRACTS.md) · [Geliştirme kuralları](AGENTS.md) · [Claude görevleri ve dosya listeleri](TASKS.md)
