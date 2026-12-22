# Sürüm 1 sözleşmeleri

Kaynak tanımlar `src/examreader/schemas.py`, `config.py`, `evaluation.py` ve `providers/base.py` dosyalarındadır. Eski şablonlar ve sonuç belgeleri sürüm 1 kullanır. Yeni şablon alanları için Layout sürüm 2 desteklenir. Pydantic tanınmayan alanları reddeder. Belgeler UTF-8 JSON, ayarlar UTF-8 TOML kullanır. Puanlar ondalık hassasiyeti korumak için JSON çıktısında dizge olarak yazılır. Bekleyen puan JSON null değeridir.

## Sınav ve geometri

- `Layout(exam_id, pages, questions)`. Her `Page(id, width, height)` boş görüntünün piksel boyutudur. `Question(id, prompts, answers)` içindeki öğeler `Region(id, page_id, rect)` biçimindedir. Sayfa sırası ve cevap bölgelerinin sırası anlamlıdır. Bölge kimlikleri şablon boyunca benzersizdir.
- `Rect(x, y, width, height)` sol üst köşeden başlar. Sağ ve alt sınır hariçtir. Her bölge tanımlı bir sayfada bütünüyle yer almalıdır. Farklı sayfalara ait cevaplar tek soruda birleşebilir.
- `AnswerKey(exam_id, questions)` içindeki `Rubric(question_id, prompt, reference, maximum, criteria)` bir soruyu açıklar. Her `Criterion(id, description, maximum)` için azami puan pozitiftir. Ölçüt toplamı tam olarak soru azamisine eşit olmalıdır. Şablon ve anahtarın soru kimlikleri eşleşir.
- `examples/synthetic/layout.json` ve `examples/answer-key.json` doğrudan kullanılabilen örneklerdir. Dinamik alan adları, öğrenci adı ve sınıf bilgisi sözleşme için gerekli değildir.

## Otomatik bölge önerisi

Dosyadan tek sayfa işleyen `live_view.process_photos` işlevi yerel tespit yetersiz kaldığında Gemini tanıma ayarlarını kullanarak boş fotoğrafı ve beklenen soru sayısını gönderir. Yanıtta her soru için sıralı `prompt` ve `answer` kutuları bulunur. Koordinatlar `[üst, sol, alt, sağ]` sırasıyla 0–1000 aralığındadır. Uygulama sayı, sınır ve çakışma denetimlerinden sonra bunları mevcut Layout sözleşmesine dönüştürür. Bağlantı veya doğrulama hatalarında bu aşama en az üç yeniden deneme hakkı kullanır. Bölge önerileri işaretli görüntüden gözden geçirilebilir.

`propose_layout(images, exam_id, settings=None) -> LayoutProposal` sıralı boş sayfa görüntülerini alır. Görüntüler dik ve yaklaşık eksen hizalı olmalı. Gri, BGR veya BGRA biçiminde `uint8` diziler kabul edilir. Her boyut en az 100 pikseldir. İsteğe bağlı `DetectionSettings` geometrik tespit eşiklerini ayarlar.

`LayoutProposal`, `schema_version` 1 ile `exam_id`, `pages`, `candidates`, `matches`, `issues` ve `layout` alanlarını döndürür. Adaylar sayfa kimliği, piksel dikdörtgeni, tür, durum, gerekçe ve ölçümleri içerir. Eşleşmeler bir soru ile istem ve cevap adaylarını ilişkilendirir. Sorunlar kod, açıklama ve varsa sayfa ve aday kimlikleri taşır. `issues` doluysa `layout` null olur ve bulunan eşleşmeler inceleme için korunur. Sorun listesi boşsa mevcut `Layout` sözleşmesine uygun bir öneri döner.

`draw_review(image, proposal, page_id)` adayları kaynak sayfanın bir kopyasında işaretler. Öğretmen eşleşmeleri kontrol edip onayladığı veya düzelttiği Layout belgesini mevcut `template --layout` komutuna verebilir. Birden fazla sayfaya yayılan soruları elle tanımlayın. Eşiklerin gerçek sınav kâğıtlarındaki başarısı henüz ölçülmedi.

## Çok sayfalı masaüstü ve öğrenci bilgileri

Kamera oturumunda öğretmen boş sayfaları sırayla çeker. Şablon oturuma özeldir. Bir veya daha fazla sayfa olabilir. Tam sayıda öğrenci sayfası ve öğretmen onayı gerekir. Örneğin [iki sayfalı şablonda](examples/synthetic/two-page-layout.json) ikinci kâğıdın ilk sayfası kendi çalışma UUID'si ile `p1` sayfasına bağlanır. İlk kâğıt daha geç tamamlanabilir. Aynı öğrencinin seçilen sayfasını yeniden çekmek diğer sayfaların konumunu değiştirmez.

Otomatik modda ilk sayfada kimlik kutusu zorunludur. Elle girişte kimlik sağlayıcısı çağrılmaz. Her iki modda da öğretmenin doldurduğu `full_name`, `class_name`, `student_number` değerleri korunur. Örneğin öğretmenin girdiği `"008"` numarası otomatik yanıttan önce gelir. Eksik kimlik bilgisi cevapların değerlendirilmesini engellemez. Kimlik incelemesi ve soru incelemesi ayrı izlenir.

Sıralı boş/dolu sayfa çiftleri tek öğrenci çalışması oluşturur. Sayfa sayıları eşit olmalıdır. Kimlikli veya yalnız cevap kutuları içeren yeni Layout sürümü 2'dir. Eski sürüm 1 şablonlar doğrudan okunur; eski uygulamada sürüm 2 kullanmak için uygulamayı güncelleyin. `identity_region` isteğe bağlı Region alanıdır. İlk sayfada yer alır ve cevap kutularıyla kesişemez. Elle çizilen şablonlarda `prompts` boş liste olabilir. Bir soru için farklı sayfalarda çizilen cevaplar sayfa sırasıyla gönderilir.

`identity/student.json` çalışma UUID'si, isteğe bağlı kırpım yolu, hata kodu ve `fields` taşır. Alanlar `full_name`, `class_name`, `student_number` (metin veya null) ve `needs_review` değerleridir. İlk sayfa hizalanamazsa, kutu eksikse veya okuma başarısızsa inceleme gerekir; diğer aşamalar devam eder. Öğretmenin düzeltmesi atomik olarak aynı belgeye kaydedilir. Kimlik kırpımı `identity/crop.png` altında yer alır. Eski kayıtlarda kimlik belgesi bulunmayabilir.

Gemini her soru için [0,1] aralığında `model_confidence` bildirir. Listede mevcut değerlerin eşit ağırlıklı ortalaması yüzdeye çevrilir ve kaç soruyu kapsadığı yazılır. Eksik değerler dışarıda tutulur. Alan eski sağlayıcı yanıtlarında isteğe bağlıdır. CER ve WER için ayrı referans gerekir.

İki sayfalı örnek için `examples/synthetic/two-page-layout.json` dosyasına bakın. İlk sayfada tek kimlik kutusu, ikinci sayfada ilk sorunun devamı ve ikinci soru bulunur.

Kamera çekiminde köşe, netlik ve sayfa doğrulaması yerel çalışır. Başarısız çekim yeni sayfa oluşturmaz. Başarısız bir yeniden çekimde önceki geçerli kare korunur. Örneğin ikinci sayfada köşe eksikse ilk sayfa korunur ve ikinci sayfa yeniden istenir. Yerel denetimden geçen karelerin dönüşümü özgün çekimden şablon piksellerine gider. Sayfa tabanlı hizalamada `diagnostics` içindeki `coverage` eşleşmelerin düzeltilmiş sayfaya yayılımını, `print_overlap` basılı ayrıntıların örtüşme oranını gösterir. Örneğin `{"coverage": 0.43, "print_overlap": 0.89}`. Eski kayıtlar farklı tanı alanları içerebilir.

## Aşama dosyaları

Aşağıda R bir öğrencinin çalışma dizinidir. Bütün görüntü referansları R'ye göredir. Dizin dışına çıkan kaynak yolları reddedilir.

| Komut | Girdiler | Çıktı |
|---|---|---|
| template | Layout ve sıralı boş görüntüler | Yeni şablon dizininde layout.json, blank-N.png, preview-N.png |
| align | Şablon dizini ve sıralı öğrenci görüntüleri | R/alignment.json, orijinal dosyalar, başarılı sayfalarda aligned-N.png ve R/template/ |
| segment | R/alignment.json ve R/template/ | R/segments/segments.json ve crop-N-M.png |
| recognize | R/segments/segments.json, kırpmalar ve TOML | R/recognition/readings.json |
| grade | R/recognition/readings.json, kâğıt kimliği ve şablonu, AnswerKey ve TOML | R/grading/result.json ve kullanılan answer-key.json kopyası. İsteğe bağlı hedef R altında yeni bir dizindir. |
| evaluate | Readings, Report, Reference | Yeni çıktı dizininde metrics.json |

`Alignment` her sayfa için orijinal dosya, kaynak boyutları, hizalanmış dosya veya null, öğrenci → şablon 3×3 matrisi veya null, tanılayıcı ölçüler ve hata kodu taşır. `Segments` soru başına sıralı `Source` kayıtlarını taşır. Source, Region alanlarına `image` ve PNG baytlarının SHA-256 özetini ekler. Sayfa hatası varsa eldeki bölgeler kayıtlı kalabilir.

`Readings` sağlayıcı ve model kimliği ile her soru için bir `Reading` içerir. Başarılı Reading kaynaklar ve Transcript içerir. Hatalı Reading hata kodu ile null transcript içerir. Grading Python işlevi yalnızca bir Reading ile Rubric ister. Dosya tabanlı CLI ayrıca koşu kimliğini ve kaynak bölge eşleşmesini doğrular.

## Sağlayıcılar

`prompt_images` isteğe bağlı `tuple[ImageInput, ...]` değeridir. Örneğin `examples/synthetic/layout.json` dosyasındaki `prompts` kutuları boş şablondan kırpılır ve basılı soru bağlamı olarak etiketlenir. Bağlam, görsel kanıtı olan okumaları ayırt etmek için kullanılır. Basılı soru metni transkripsiyona girmez. Tereddüt yalnızca öğrenci cevap bölgesine bağlanır. `prompts` boşsa model okunabilen öğrenci metninden bağlam çıkarır. Mock sağlayıcı bağlam görüntülerini kullanmaz.

`openai-compatible` tanıma sağlayıcısı, sıralı cevap kırpımlarını PNG veri URI’ları olarak Chat Completions'a gönderir ve aynı Transcript JSON sözleşmesini kullanır. Boş sayfa bölge önerisi ve ilk sayfa kimlik okuması ayrı isteklerdir. Okuma ve puanlamanın ikisi için Deploy yapılandırması `examples/deploy-deepseek-full.toml` dosyasındadır.

```python
recognize(question_id, images, *, timeout_seconds, prompt_images=()) -> Reply
grade(rubric, student_answer, *, source_hashes, timeout_seconds) -> Reply
```

- Tanımada `images` sıralı `tuple[ImageInput, ...]` olup her öğe `region_id` ve PNG `bytes` taşır. Sağlayıcı yalnızca öğrenci yazısını aktarır. Öğrencinin yazımını ve boşluklarını korur, eksikleri tamamlamaz. `Transcript(status, text, doubts, model_confidence)` JSON'u döner. `read` okunmuş, `blank` boş dizge, `uncertain` tereddütlü, `unreadable` kısmen veya tümüyle okunamayan metindir. Okunamayan parça `[okunamadı]` işaretiyle gösterilir. Son iki durum kaynak bölgede `Doubt(region_id, excerpt, reason)` gerektirir. Excerpt transkripsiyonda bulunan bir parçadır.
- Puanlamada `student_answer` güvenilmeyen Transcript verisidir. `rubric` öğretmen tanımıdır. Kaynak özetleri yerel izlenebilirlik ve mock eşleştirme içindir. Bunların uzak servise gönderilmesi gerekmez. `Proposal(awards, reason, needs_review)` döner. Her `Award(criterion_id, score, reason)` tam bir ölçüte karşılık gelir. Her ölçüt bir kez yer alır. Kısmi puan geçerlidir. Uygulama toplamı hesaplar ve sınırları denetler. İnceleme istenen öneride bulunan ölçüt puanları öğretmen için taslaktır.
- `Reply.raw` sağlayıcının yapılandırılmış **model yanıt metnidir**. HTTP üstbilgilerini veya kimlik doğrulama alanlarını içermez. `Reply.usage` desteklenen input/output token sayılarını ve biliniyorsa USD maliyetini taşır. Bilinmeyen alanlar null kalır.
- Adaptör her çağrı için yeni mesaj dizisi kullanır. Ağ zaman aşımını `TimeoutError`, bağlantı kesintisini `ConnectionError`, kalıcı sağlayıcı sorununu `ProviderFailure` olarak bildirir. Yeniden denemeyi Audit yürütür. `retries = 1` en çok iki girişimdir. Geçersiz şema veya sınır ihlali `invalid_output` olur.
- Config içinde `[recognition]` ve `[grading]` ayrı `ProviderSettings` tablolarıdır. `provider`, `model`, `endpoint`, `api_key_env`, `timeout_seconds`, `retries` ve mock için TOML dosyasına göre çözümlenen `fixture` alanları tanımlıdır. Her aşama kendi sağlayıcısını seçer. Puanlama ek olarak `openai-compatible` destekler.

`OpenAICompatibleGradingProvider` HTTPS taban adresine `/chat/completions` ekler ve anahtarı `Authorization: Bearer` başlığında iletir. Sistem talimatı ayrı mesajdır. Rubrik ve transkripsiyon kullanıcı mesajındaki ayrı JSON alanlarıdır. `choices[0].message.content` mevcut puanlama sözleşmesiyle doğrulanır. Deploy üzerinde DeepSeek ayarları `examples/deploy-deepseek.toml` dosyasındadır.

### Gemini tanıma ve puanlama adaptörleri

`GeminiRecognitionProvider(settings)` Python üzerinden kullanılabilir. `provider = "gemini"`, görüntü ve JSON çıktısı destekleyen bir `model` kimliği ve `api_key_env` gerekir. Model kimliği `models/` öneki olmadan yazılır. İsteğe bağlı `endpoint` bir HTTPS taban adresidir. API anahtarı seçilen uç noktaya kimlik başlığında gönderilir.

Tanıma adaptörü görüntü sırasını korur ve modele bölge transkripsiyonlarını satır sonuyla birleştirmesini söyler.

`GeminiGradingProvider(settings)` ayrı bir `ProviderSettings` alır. Öğretmen rubriğini ve öğrenci transkripsiyonunu ayrı JSON belgeleri olarak gönderir. Her ölçüt için gerekçeli bir öneri ister. Kesin puanı uygulama doğrular ve hesaplar. Görev 2 için seçilen başlangıç puanlama ayarı `model = "gemini-3.8-flash"` ve `api_key_env = "GEMINI_API_KEY"` değerleridir. Model kimliği yapılandırmadan okunur.

İki adaptörde de zaman aşımı soket işlemleri için uygulanır. Toplam istek süresi için ayrı bir sınır yoktur. CLI her aşamanın sağlayıcısını ayrı kurar.

### Deneysel Antigravity CLI görsel okuması

`thought_level = "low"` görsel istekler için ACP düşünme seviyesini seçer. Alan yoksa oturumun mevcut ayarı kullanılır. ACP istenen seviyeyi doğrulayamazsa görsel gönderilmez.

`[recognition]` altında `provider = "antigravity-cli"` kullanılır. `agy` çalıştırılabilir dosyası `PATH` üzerinde olmalıdır. `model` alanı ACP oturumundaki model kimliğidir. Kimlik doğrulama Antigravity CLI oturumundan gelir. Bu aşama `endpoint` veya `api_key_env` kullanmaz. El yazısı tanıma, otomatik boş sayfa bölge önerisi ve ilk sayfa kimlik okuması bu ayarı kullanır.

Her çağrı ayrı bir çalışma dizininde ve tek bir ACP oturumunda çalışır. Görüntüler `image/png` ekleridir. Sistem talimatı araçları kapalı yerel ajan profilindedir. Model metni mevcut şemalarla doğrulanır. Adaptör süre sınırını oturuma uygular. Çıkış tanıları genel loglara yazılmaz. CLI kendi oturum geçmişini saklayabilir. Bu seçenek anonim veya sentetik denemeler içindir. `examples/antigravity-cli.toml` okuma için Antigravity'yi, puanlama için Deploy DeepSeek'i seçer.

## Sonuçlar, olaylar ve ölçüm


`Report(run_id, exam_id, provider, model, readings_file, questions, maximum, total, pending)` her sorunun durumunu içerir. `graded` kayıtlarında onaylanan ölçütlerin toplamı verilir. `needs_review` için gerekçe ve null kesin puan saklanır. Dosya, transkripsiyonu çoğaltmadan ilgili Readings belgesine bağlanır.

Aşama dizinindeki `stage.json` süreyi saniye cinsinden kaydeder. Sağlayıcı çağrısı yapılan aşamalarda `events.jsonl` soru, sağlayıcı, model, girişim, süre, kullanım, hata kodu ve yeniden deneme kararını içerir. Başarılı yanıtın doğrulanmış kopyası `validated-N.json` dosyasındadır. `save_raw = true` ise gelen model metni doğrulama başarısız olsa bile `raw-N-attempt.txt` dosyasında kalır. Süre ve maliyet alanları ayrı anlam taşır. Mock maliyeti bildirmez.

`Reference(exam_id, run_id?, questions)` ile her soru için isteğe bağlı `text` ve `teacher_score` sağlanır. Gerçek deneyde referansı doğru öğrenciye bağlamak için run_id girin. Yeniden üretilebilir sentetik örnekte run_id atlanabilir. CER Unicode kod noktaları, WER boşlukla ayrılan sözcükler üzerinde Levenshtein uzaklığı kullanır. Büyük/küçük harf, noktalama ve aksanlar korunur. Paylar ve referans uzunlukları kâğıt genelinde toplanır. Karşılaştırılabilen boş referansa yapılan eklemeler paya girer. Toplam payda sıfırsa oran null olur. Transkripsiyonu olmayan sorular paya veya paydaya girmez. Rapor metin ve puan için referans ve karşılaştırılabilen kayıt sayılarını ayrı verir. Öğretmen puanı farkı kesin puanı olan sorularda ortalama mutlak farktır; ölçek ham sınav puanıdır.


## Toplu rapor ve şablon önerisi CLI sözleşmesi

`detect --exam-id ID --pages PAGE ... --out DIR` öneriyi proposal.json ve her sayfanın review-N.png görüntüsüyle yayımlar. Sorunsuz öneride layout.json da bulunur. İnceleme gerektiren bir öneri geçerli çıktıdır.

`report --paper RUN REF [--paper RUN REF ...] --out DIR` her kâğıt için run_id ile bağlı Reference ister. Yinelenen koşu, soru veya sınav uyuşmazlığı hata üretir. report.json soru sonuçlarını (exam_id, question_id) ile gruplar. CER/WER payları ve paydaları toplanır. Puan farkı model eksi öğretmendir. Eksik çiftler ve inceleme sayıları ayrı bildirilir. operations alanı öğrenci metnini içermez. Örnek kullanım PILOT.md içindedir.
