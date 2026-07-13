<div align="center">

# 🫁 Radyolojik Röntgen Sınıflandırma
### YOLOv8 ile COVID-19 · Normal · Viral Pnömoni Ayrımı

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv8-0B23A9?style=for-the-badge&logo=yolo&logoColor=white" alt="Ultralytics YOLOv8"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
</p>

</div>

---

## 📖 Genel Bakış

Bu proje, göğüs röntgeni (chest X-ray) görüntülerini **Ultralytics YOLOv8** sınıflandırma mimarisi ile üç kategoriye ayıran bir derin öğrenme modelidir:

<div align="center">

| 🦠 COVID-19 | ✅ Normal | 🌡️ Viral Pnömoni |
|:---:|:---:|:---:|

</div>

Model, ImageNet üzerinde ön-eğitilmiş `yolov8l-cls` ağırlıklarından başlayarak **transfer öğrenme** ile eğitilmiştir ve doğrulama setinde **%98,61 Top-1 doğruluk** başarımına ulaşmıştır.

---

## 🧠 Model & Eğitim Detayları

<div align="center">

| Parametre | Değer |
|:---|:---:|
| **Mimari** | YOLOv8l-cls |
| **Başlangıç ağırlıkları** | `yolov8l-cls.pt` (ImageNet ön-eğitimli) |
| **Görev** | Görüntü sınıflandırma (3 sınıf) |
| **Girdi boyutu** | 224 × 224 |
| **Epoch** | 25 |
| **Batch boyutu** | 16 |
| **Optimizasyon** | auto (SGD/Adam), `lr0 = 0.01` |
| **Donanım** | GPU (CUDA) |

</div>

---





## ⚙️ Kurulum

```bash
git clone https://github.com/<kullanici-adiniz>/image_classification.git
cd image_classification

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install ultralytics
```

---

## 🚀 Kullanım (Inference)

### Python ile

```python
from ultralytics import YOLO

model = YOLO("runs/classify/yolo_classification/weights/best.pt")

results = model.predict(source="inference", save=True)

for r in results:
    label = r.names[r.probs.top1]
    conf  = r.probs.top1conf.item()
    print(f"{r.path}  →  {label}  ({conf:.2%})")
```

### CLI ile

```bash
yolo classify predict \
     model=runs/classify/yolo_classification/weights/best.pt \
     source=inference \
     save=True
```

Tahmin edilen görüntüler `runs/classify/predict/` klasörüne kaydedilir.

### Sıfırdan eğitim

```python
from ultralytics import YOLO

model = YOLO("yolov8l-cls.pt")

model.train(
    data="data/covid_classification",
    imgsz=224,
    epochs=25,
    batch=16,
    workers=8,
    device=0,
    name="yolo_classification"
)
```

---

## 📊 Performans Metrikleri

<div align="center">

| Metrik | Değer |
|:---|:---:|
| 🎯 **En iyi Top-1 Doğruluk** | **%98,61** |
| 📈 Top-5 Doğruluk | %100,00 |
| 📉 En düşük Doğrulama Kaybı | 0,041 |

</div>

<div align="center">

<table>
  <tr>
    <td align="center" width="33%">
      <b>Karışıklık Matrisi</b><br/><br/>
      <img src="runs/classify/yolo_classification/confusion_matrix.png" alt="Confusion Matrix" width="100%"/>
    </td>
    <td align="center" width="33%">
      <b>Normalize Karışıklık Matrisi</b><br/><br/>
      <img src="runs/classify/yolo_classification/confusion_matrix_normalized.png" alt="Normalized Confusion Matrix" width="100%"/>
    </td>
    <td align="center" width="33%">
      <b>Kayıp & Doğruluk Eğrileri</b><br/><br/>
      <img src="runs/classify/yolo_classification/results.png" alt="Results" width="100%"/>
    </td>
  </tr>
</table>

</div>

---

## 🔬 Örnek Test Sonuçları

<div align="center">

<table>
  <tr>
    <td align="center" width="33%">
      <img src="runs/classify/predict/COVID-5.jpg" alt="COVID tahmini" width="100%"/><br/>
      <sub>🦠 <b>COVID-19</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="runs/classify/predict/Normal-1.jpg" alt="Normal tahmini" width="100%"/><br/>
      <sub>✅ <b>Normal</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="runs/classify/predict/Viral%20Pneumonia-1.jpg" alt="Viral Pnömoni tahmini" width="100%"/><br/>
      <sub>🌡️ <b>Viral Pnömoni</b></sub>
    </td>
  </tr>
</table>

</div>

---

## 🛠️ Kullanılan Teknolojiler

**Python · PyTorch · Ultralytics YOLOv8 · OpenCV · Jupyter Notebook**

---

## 📁 Proje Yapısı

```
image_classification/
├── data/                            # Veri seti (repoya dahil değil)
├── inference/                       # Örnek test görselleri
├── runs/classify/
│   ├── yolo_classification/         # Eğitim çıktıları & grafikler
│   │   └── weights/best.pt          # En iyi model ağırlıkları
│   └── predict/                     # Tahmin çıktıları
├── image_classification.ipynb       # Eğitim & inference not defteri
├── yolov8l-cls.pt                   # Başlangıç ağırlıkları
├── .gitignore
└── README.md
```

> ⚠️ Bu model yalnızca araştırma ve eğitim amaçlıdır; klinik tanı için tek başına kullanılamaz.
