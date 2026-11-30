# Çok Kipli Deepfake Tespiti: sahte yüzü, sahte sesi ve uyuşmayan dudakları yakalamak

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-FakeAVCeleb%20v1.2-blue" />
  <img src="https://img.shields.io/badge/any--AUC-0.9994-brightgreen" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

> Marmara Üniversitesi · Yapay Zekâ dersi grup projesi · FakeAVCeleb v1.2 üzerinde **video + ses + dudak uyumu** ile birleşik (çok kipli) deepfake tespiti.

[English](README.md) · **Türkçe**

## Bu nedir?

Bir deepfake yüzü, sesi ya da ikisini birden taklit edebilir. Yalnızca görüntüye bakan bir dedektör, yüzün gerçek ama sesin yapay olduğu videoları kaçırır. Bu proje **aynı anda bakıyor, dinliyor ve dudak uyumunu kontrol ediyor**; üç ayrı cevap veriyor: video sahte mi, ses sahte mi, herhangi bir şey sahte mi?

- **Test setinde neredeyse kusursuz:** daha önce görülmemiş 3.276 test klibinde "herhangi bir şey sahte" için AUC **0,9994** (1,0 kusursuz).
- **Gerçek yüzdeki sahte sesi yakalıyor:** yalnızca sesin yapay olduğu kliplerin **%93,3**'ü; sadece görüntüye bakan bir model bu durumu neredeyse hiç yakalayamıyor.
- **Adil test:** test videolarındaki kişiler eğitimde hiç yer almıyor; model yüzleri değil sahtecilik izlerini öğreniyor.

![Dedektör nasıl karar verir](docs/images/how_it_works_tr.svg)

![Gerçek yüz, sahte ses: kim yakalıyor?](docs/images/fake_voice_tr.svg)

## Özet

Tüm **FakeAVCeleb v1.2** veri seti (21.544 video) üzerinde eğitilmiş **çok kipli bir deepfake dedektörü**. Üç kipi birleştiriyor: **Xception** (görüntü kareleri), **Wav2Vec 2.0** (ses) ve hafif bir **3B+2B CNN dudak uyumu akışı**. Bunlar **geç kaynaştırma** ile ortak bir MLP gövdesine bağlanıyor ve **üç görev başlığı** (video-sahte, ses-sahte, herhangi-sahte) üretiyor.

Ana fikir: tek bir ikili etiket (çok dengesiz, ~1:42) yerine **çok görevli denetim** kullanmak; böylece her kip ayrı puanlanıyor. Çok kipliliğin asıl değeri burada görünüyor: yalnızca sesin sahte olduğu *Gerçek Video / Sahte Ses* kategorisi, sadece görüntüye bakan bir model için görünmez; bu model ise **%93,3 duyarlılıkla** yakalıyor.

**Test sonuçları (v3 temel):** any-AUC **0,9994**, video-AUC 0,9991, audio-AUC 0,9982. Depoda ayrıca bir ablasyon çalışması, çapraz dikkat ile kaynaştırma denemeleri (v4), TTA + eşik/sıcaklık son işleme ve önceden eğitilmiş SyncNet karşılaştırması var.

> ⚠️ Bu depo yalnızca **kod, belge ve sonuç dosyalarını** içerir. Eğitilmiş model ağırlıkları ve FakeAVCeleb video klipleri (boyut, yalnızca araştırma lisansı ve gizlilik nedeniyle) **dahil değildir**.

Ek belgeler (İngilizce): [Model kartı](MODEL_CARD.md) · [Mimari](docs/ARCHITECTURE.md) · [Yol haritası](docs/ROADMAP.md) · [Demo README](demo_site/README.md)

## Mimari

```text
            ┌─────────────────────┐
 video ───► │ Xception (ince ayar)│ ─┐
 kareleri   └─────────────────────┘  │
            ┌─────────────────────┐  │   ┌──────────┐   ┌─ head_video (sigmoid)
 ses ─────► │ Wav2Vec 2.0 (sabit) │ ─┼─► │ MLP gövde│ ─►├─ head_audio (sigmoid)
            └─────────────────────┘  │   └──────────┘   └─ head_any   (sigmoid)
            ┌─────────────────────┐  │      geç
 dudak+mel► │ 3B+2B CNN Uyum      │ ─┘   kaynaştırma
            └─────────────────────┘
```

- **Görüntü akışı:** 8 kareden Xception öznitelikleri → ortalama+std havuzlama → 512 boyut.
- **Ses akışı:** 3 sn ses → Wav2Vec 2.0 (sabit) → 512 boyut.
- **Uyum akışı:** dudak kesitleri (3B CNN) + mel spektrogram (2B CNN) → dudak–ses uyumu.
- **Gövde + 3 başlık:** birleştirilmiş 3×512 → 512 → 256 → {video, ses, herhangi}.

## 📊 Test sonuçları (v3 temel)

```
Görev    │  AUC    │  F1     │  Kesinlik  │  Duyarlılık
─────────┼─────────┼─────────┼────────────┼────────────
video    │ 0.9991  │ 0.9994  │   1.0000   │ 0.9987
ses      │ 0.9982  │ 0.9875  │   0.9889   │ 0.9860
herhangi │ 0.9994  │ 0.9984  │   0.9997   │ 0.9972
```

### Kategoriye göre duyarlılık (çok kipliliğin somut değeri)

| Kategori | n | any_recall |
|---|---:|---:|
| Gerçek-Gerçek | 75 | (kontrol) |
| Sahte-Gerçek | 1485 | 0,9973 |
| **Gerçek-Sahte** | **75** | **0,9333** ⭐ |
| Sahte-Sahte | 1641 | 1,0000 |

→ Gerçek-Sahte (yalnızca ses sahte): 75'te 70 yakalandı. Sadece görüntüye bakan bir model bu kategoride ~%0 alır.

### Ablasyon (any AUC)

![Her parça ne katıyor](docs/images/ablation_tr.svg)

<details>
<summary>Ham sayılar ve ROC eğrileri</summary>

```
Tam çok kipli       0.9994  ← temel
Görüntü yok         0.7618  ← görüntü kritik
Ses yok             0.9993
Sadece görüntü      0.9921  ← yanıltıcı derecede yüksek (Gerçek-Sahte kategorisini kaçırır!)
Sadece ses          0.6393  ← çok zayıf
Sadece uyum         0.7596
```

![Üç görev için ROC eğrileri](results/roc_3tasks.png)

</details>

## Kurulum ve çalıştırma

<details>
<summary><b>Bağımlılıklar, model ağırlıkları ve demo</b></summary>

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ önerilir. Eğitim için GPU (CUDA) gerekir; demo CPU'da da (yavaş) çalışır.

Eğitilmiş `best_model.pt` depoda **yoktur**: `notebook_v2/deepfake_v3.py` ile eğitebilir (FakeAVCeleb gerekir) ya da kendi kontrol noktanızın yolunu ortam değişkeniyle verebilirsiniz.

```bash
cd demo_site
#   Windows PowerShell:  $env:MODEL_PATH = "C:\path\to\best_model.pt"
#   Linux/Mac:           export MODEL_PATH=/path/to/best_model.pt
python app.py
# → http://127.0.0.1:5000
```

`MODEL_PATH` olmadan demo açılır ve model uyarısı gösterir; model yüklenene kadar analiz çalışmaz. Kendi videonuzu yükleyebilir ya da `demo_site/samples/` klasörüne örnek (`.mp4`, `.mov`, `.avi`, `.mkv`) ekleyebilirsiniz.
</details>

<details>
<summary><b>Eğitim, tek video analizi, testler ve sonuç özeti</b></summary>

```bash
set DATASET_ROOT=C:\path\to\FakeAVCeleb_v1.2
set WORK_DIR=C:\path\to\work
python notebook_v2/deepfake_v3.py --stage scan
python notebook_v2/deepfake_v3.py --stage train --epochs 12 --batch 24 --workers 4
python notebook_v2/deepfake_v3.py --stage eval
python notebook_v2/deepfake_v3.py --stage ablation
```

Kısa Colab rehberi: [notebook_v2/colab_quickstart.md](notebook_v2/colab_quickstart.md).

```bash
python scripts/analyze_video.py --model C:\path\to\best_model.pt --video C:\path\to\sample.mp4
python scripts/analyze_video.py --model C:\path\to\best_model.pt --video C:\path\to\sample.mp4 --json --output report.json
pytest tests
python scripts/summarize_results.py --results-dir results --output evaluation_summary.md
```
</details>

## Veri seti ve etik

- **Veri seti:** [FakeAVCeleb v1.2](https://github.com/DASH-Lab/FakeAVCeleb), 21.544 video. Kişiye göre ayrık bölme (350/75/75 ünlü; eğitim/doğrulama/test arasında hiç örtüşme yok), böylece model yüz tanıma değil sahtecilik izlerini öğrenir.
- **Lisans/dağıtım:** FakeAVCeleb yalnızca araştırma lisanslıdır ve **yeniden dağıtılması yasaktır**; bu yüzden klipler ve eğitilmiş ağırlıklar burada yoktur. Veri setine erişmek için resmi lisans sözleşmesini imzalamak gerekir.
- **Etik:** bu çalışma **savunma amaçlıdır**; deepfake *üretmek* için değil *tespit etmek* içindir. Yüksek puanlar (~%99,94) sorunun "çözüldüğü" anlamına gelmez: Wav2Lip ve SV2TTS izleri belirgindir ve başka veri setlerindeki başarım henüz bilinmiyor.

## Ekip

- **Nur Yağmur Tuncer** — [@yagmurtncr](https://github.com/yagmurtncr)
- 11. Grup takım projesi · Yapay Zekâ dersi · Marmara Üniversitesi
- Tarih: 2026-06

Lisans: MIT.
