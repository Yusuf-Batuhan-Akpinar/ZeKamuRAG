# TÜBİTAK RAG Projesi 🔬

Gemini API kullanarak geliştirilmiş, belge tabanlı Soru-Cevap (RAG) sistemi.

## 🎯 Özellikler

- ✅ PDF belgelerinden otomatik bilgi çıkarma
- ✅ FAISS vektör veritabanı ile hızlı arama
- ✅ Gemini ile yanıt üretimi (Groq da seçilebilir)
- ✅ Streamlit ile modern web arayüzü
- ✅ Halüsinasyon önleme mekanizması
- ✅ Kaynak belge referansları

## 📋 Gereksinimler

- Python 3.10 veya üzeri
- Gemini API Key
- İnternet bağlantısı (API çağrıları ve ilk açılışta yaklaşık 2 GB'lık bge-m3 modeli için)

## 🚀 Kurulum

### 1. Projeyi İndirin
```bash
cd rag-tubitak-project
```

### 2. Sanal Ortam Oluşturun (Opsiyonel ama Önerilen)
```bash
python -m venv venv

# Windows için:
venv\Scripts\activate

# Linux/Mac için:
source venv/bin/activate
```

### 3. Gereksinimleri Yükleyin
```bash
pip install -r requirements.txt
```

### 4. Gemini API Key Ayarlayın

#### Yöntem 1: Environment Variable (Önerilen)
```bash
# Windows PowerShell:
$env:GEMINI_API_KEY="your_api_key_here"

# Windows CMD:
set GEMINI_API_KEY=your_api_key_here

# Linux/Mac:
export GEMINI_API_KEY="your_api_key_here"
```

#### Yöntem 2: .env Dosyası
```bash
# .env.example dosyasını kopyalayın
copy .env.example .env

# .env dosyasını düzenleyin ve API key'inizi ekleyin
```

**API Key Nasıl Alınır?**
1. https://aistudio.google.com/apikey adresine gidin
2. Google hesabınızla giriş yapın
3. "Create API Key" butonuna tıklayın
4. Oluşturulan key'i kopyalayın

### 5. PDF Belgelerinizi Ekleyin
```bash
# data/ klasörü otomatik oluşturulacaktır
# PDF dosyalarınızı data/ klasörüne kopyalayın

# Ya da Sayıştay denetim raporlarını indirin (yaklaşık 90 rapor):
python rapor_indir.py
```

## 💻 Kullanım

### Uygulamayı Başlatın
```bash
streamlit run app.py
```

Tarayıcınızda otomatik olarak `http://localhost:8501` açılacaktır.

### Adım Adım Kullanım

1. **PDF Belgelerini Ekleyin**: `data/` klasörüne PDF dosyalarınızı kopyalayın

2. **Sistemi Başlatın**: Sol sidebar'daki "Sistemi Başlat" butonuna tıklayın

3. **Soru Sorun**: Ana ekrandaki chat kutusuna sorunuzu yazın

4. **Cevabı Alın**: Sistem sadece yüklediğiniz belgelerden cevap üretecektir

5. **Kaynakları İnceleyin**: Cevabın altındaki "Kaynak Belgeler" bölümünü açarak referansları görebilirsiniz

## 📁 Proje Yapısı

```
rag-tubitak-project/
│
├── app.py                  # Ana uygulama dosyası
├── istem.py                # Yanıt istemi ve kaynak gösterimi
├── seffaflik.py            # Şeffaflık puanı hesaplama
├── degerlendirme.py        # Recall@k, MRR, EM, F1 ve Groundedness ölçümü
├── seffaflik_raporu.py     # Rapor bazında şeffaflık puanları
├── rapor_indir.py          # Sayıştay raporlarını data/ klasörüne indirir
├── tests/                  # pytest testleri
├── requirements.txt        # Python bağımlılıkları
├── .env.example           # API key şablon dosyası
├── README.md              # Bu dosya
│
├── data/                  # PDF belgeleriniz (siz oluşturacaksınız)
│   ├── belge1.pdf
│   ├── belge2.pdf
│   └── ...
│
└── vectorstore/           # FAISS vektör veritabanı (otomatik oluşur)
    ├── index.faiss
    └── index.pkl
```

## 🔧 Yapılandırma

### Model Ayarları

`app.py` dosyasında aşağıdaki parametreleri değiştirebilirsiniz:

```python
# LLM Modeli
# Yanıt modeli kodda değil, .env dosyasında seçilir:
# LLM_PROVIDER=gemini
# LLM_MODEL=gemini-3.5-flash-lite

# Chunk Ayarları
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,        # .env, varsayılan 5000; Her parça boyutu
    chunk_overlap=CHUNK_OVERLAP,  # .env, varsayılan 300; Parçalar arası örtüşme
)

# Retrieval Ayarları
retriever=self.vectorstore.as_retriever(
    search_kwargs={"k": 5}  # Kaç belge parçası getirileceği
)
```

## 📊 Şeffaflık Puanı

`T = 0,25·A + 0,35·C + 0,20·R + 0,20·H` (A: Erişilebilirlik, C: Tutarlılık, R: Güncellik, H: Hesap Verebilirlik)

Puan, getirilen her metin parçası için kurallarla hesaplanır. Güncellik sabit bir analiz yılına göre ölçülür
(varsayılan 2026, `.env` içinde `ANALYSIS_YEAR` ile değişir).

## 🧪 Test ve Değerlendirme

```bash
pip install -r requirements-dev.txt
python -m pytest

# Vektör veritabanı oluşturulduktan sonra, kontrol kümesiyle:
python degerlendirme.py --gold goldset.csv --split test

# Her raporun ortalama şeffaflık puanı:
python seffaflik_raporu.py
```

Kontrol kümesinin sütunları `degerlendirme.py` dosyasının başında açıklanmıştır.

## ⚠️ Sorun Giderme

### "GEMINI_API_KEY bulunamadı" Hatası
- API key'in doğru ayarlandığından emin olun
- Terminal/PowerShell'i yeniden başlatın

### "PDF dosyası bulunamadı" Uyarısı
- `data/` klasörünü oluşturun
- PDF dosyalarını bu klasöre kopyalayın
- "Sistemi Başlat" butonuna tekrar tıklayın

### Yavaş Yanıt Süresi
- `LLM_MODEL` ile daha küçük bir model seçin (`python check_models.py` listeler)
- `chunk_size` değerini düşürün
- İnternet bağlantınızı kontrol edin

### Hatalı Cevaplar
- `temperature` değerini düşürün (0.1-0.2)
- Prompt şablonunu daha spesifik hale getirin
- Daha kaliteli/yapılandırılmış PDF'ler kullanın

## 📝 Notlar

- **Veri Gizliliği**: Belgeler yerel vektör veritabanında saklanır; yanıt üretirken ilgili parçalar Gemini API'ye (seçildiyse Groq'a) gönderilir. Gemini'nin ücretsiz katmanında gönderilen içerik Google ürünlerini geliştirmek için kullanılabilir
- **API Limitleri**: Gemini API'nin ücretsiz kotası sınırlıdır
- **Performans**: İlk çalıştırmada vektör oluşturma biraz zaman alabilir
- **Güncelleme**: Yeni PDF eklerseniz `vectorstore/` klasörünü silin ve sistemi yeniden başlatın

## 🤝 Katkıda Bulunma

Bu bir TÜBİTAK projesi olduğu için kod temiz ve yorumlu tutulmuştur. 
Geliştirme önerileri için lütfen proje sorumlusuyla iletişime geçin.

## 📄 Lisans

TÜBİTAK Projesi - Sadece eğitim ve araştırma amaçlıdır.

## 🆘 Destek

Sorun yaşarsanız:
1. Bu README dosyasını dikkatlice okuyun
2. `app.py` içindeki Türkçe yorumları inceleyin
3. Hata mesajlarını not alın
4. Proje ekibiyle iletişime geçin

---

**Geliştirici Notu**: Bu proje LangChain, FAISS ve Gemini API'sini kullanır. 
Her bileşen modüler yapıda olup, ihtiyaca göre özelleştirilebilir.
