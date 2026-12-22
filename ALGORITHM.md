# ExamReader algoritma şeması

## Genel bakış

```mermaid
flowchart TD
    A["Boş sınavdan şablon oluştur"] --> B["Öğrenci sayfalarını şablona hizala"]
    B --> C["Cevap bölgelerini kırp ve el yazısını oku"]
    C --> D{"Cevap alanları tam mı ve<br/>okuma sonucu kesin mi?"}
    D -->|Evet| E["Cevabı rubriğe göre puanla"]
    D -->|Hayır| F["Soruyu öğretmen incelemesine ayır"]
    E -->|Puan doğrulandı| G["Soru sonuçlarını raporla"]
    E -->|İnceleme gerekiyor| F
    F --> G
    G --> H["Tüm soruların kesin puanı varsa kâğıt toplamını yaz"]
```

## Kâğıt işleme akışı

```mermaid
flowchart TD
    B["Boş sayfalar"] --> L["Soru ve cevap bölgelerini tanımla<br/>Elle veya alan önerisiyle"]
    L --> T["Şablonu doğrula ve kaydet<br/>layout.json, boş sayfalar ve önizlemeler"]
    T --> A["Her kâğıt için yeni UUID ve çalışma dizini<br/>Şablonun kopyasını ve özgün sayfaları sakla"]
    S["Sıralı öğrenci sayfaları<br/>Dosya veya onaylanmış kamera çekimleri"] --> A
    A --> H["Sayfaları şablona hizala<br/>Dönüşümü veya sayfa hatasını alignment.json'a yaz"]
    H -.-> I["Kimlik okuma etkinse ilk sayfadaki kimlik kutusunu<br/>ayrı işle ve identity/student.json'a yaz"]
    H --> C["Cevap bölgelerini görünürlük denetiminden geçir<br/>Kırpımları ve durumları segments.json'a yaz"]
    C --> R["Soruları sırayla tanı<br/>recognition/readings.json"]
    R --> G{"Cevap anahtarı sınav ve<br/>soru kimlikleriyle eşleşiyor mu?"}
    K["Cevap anahtarı ve rubrikler"] --> G
    G -->|Hayır| X["Puanlama aşamasını durdur"]
    G -->|Evet| P["Her soru için rubriği uygula<br/>Kesin puanı veya inceleme durumunu kaydet"]
    P --> D{"İnceleme bekleyen soru var mı?"}
    D -->|Evet| N["Kâğıt toplamı null"]
    D -->|Hayır| M["Kâğıt toplamı kesin soru puanlarının toplamı"]
    N --> O["grading/result.json"]
    M --> O
    R -.-> E["İsteğe bağlı değerlendirme<br/>CER, WER ve öğretmen puanı farkı"]
    O -.-> E
    F["Öğretmen referansı"] -.-> E
```

Fotoğraf hizalaması sayfayı perspektif düzeltmesiyle şablon düzlemine taşır. SIFT eşleşmeleri ve RANSAC ile kalan dönüşümü hesaplar ve doğrular. Uygun kenarsız şablon ve taramalarda ORB tabanlı yol da kullanılabilir. Kamerada geçersiz çekim sayfa sırasını ilerletmez. Kabul edilen çekimin dönüşümü hizalama aşamasında yeniden kullanılır.

## Soru düzeyinde kararlar

```mermaid
flowchart TD
    Q["Soruya ait sıralı cevap bölgeleri"] --> V{"Bütün bölgeler hizalanmış ve<br/>kaynak fotoğrafta tamamen görünür mü?"}
    V -->|Hayır| E["Okuma hatasını kaydet"]
    V -->|Evet| H["Kırpımların dosya özetini doğrula"]
    H -->|Uyuşmazlık| X["Tanıma aşamasını durdur"]
    H -->|Geçerli| R["Tanıma sağlayıcısı<br/>Cevap kırpımları ve varsa basılı soru kırpımları"]
    R --> T{"Doğrulanmış transkripsiyon var mı?"}
    T -->|Hayır| E
    T -->|Evet| S{"Transkripsiyonun durumu"}
    S -->|Tereddütlü veya okunamayan| D["Tereddütleri kaynak cevap bölgeleriyle ilişkilendir"]
    S -->|Okunmuş veya boş| G["Puanlama sağlayıcısı<br/>Öğrenci transkripsiyonu ve rubrik"]
    G --> P{"Ölçüt puanları geçerli mi ve<br/>öneri incelemesiz kabul edilebilir mi?"}
    P -->|Hayır| W["İnceleme gerekli<br/>Kesin soru puanı null"]
    E --> W
    D --> W
    P -->|Evet| U["Kesin soru puanı<br/>Doğrulanmış ölçüt puanlarının toplamı"]
```

Tanıma çağrısının girdileri görsellerle sınırlıdır. Transkripsiyon öğrencinin yazımını korur. Uygulama, her rubrik ölçütünün öneride bir kez yer almasını ve puanın ölçüt sınırları içinde kalmasını denetler. Sağlayıcı zaman aşımı, bağlantı hatası veya geçersiz yanıt durumunda ayarlardaki sınır kadar yeniden dener. Kalıcı hata ve deneme hakkının dolması soru incelemesine yol açar. Diğer sorular işlenmeye devam eder.

Akış, [işlem hattı](src/examreader/pipeline.py), [kamera oturumu](src/examreader/camera_session.py), [tanıma](src/examreader/recognition.py), [puanlama](src/examreader/grading.py) ve [çağrı denetimi](src/examreader/telemetry.py) modüllerine dayanır. Dosya ve sağlayıcı ayrıntıları [sözleşmelerde](CONTRACTS.md) yer alır.
