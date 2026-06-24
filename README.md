# DL-SkinLesion-FaceEmotion-Classification

> **Tema 2 - Inteligenta Artificiala (3 CB, UNSTPB)** — pipeline complet de *deep learning* (invatare profunda) cu **PyTorch** pentru clasificarea imaginilor pe doua probleme reale: **leziuni dermatoscopice de piele** (`Vai de pielea mea`) si **recunoasterea emotiilor faciale** (`You're on candid camera`).

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

---

## Cuprins

1. [Despre proiect](#despre-proiect)
2. [Rezultate Kaggle](#rezultate-kaggle)
3. [Structura repository-ului](#structura-repository-ului)
4. [Modulele principale](#modulele-principale)
5. [Capturi din notebook](#capturi-din-notebook)
6. [Quick start](#quick-start)
7. [Metoda pe scurt](#metoda-pe-scurt)
8. [Stack tehnic](#stack-tehnic)
9. [Nota despre cursoragent](#nota-despre-cursoragent)

---

## Despre proiect

Tema cere implementarea, antrenarea si evaluarea de modele neurale pe doua *dataset*-uri (seturi de date) dezechilibrate:

| Dataset | Continut | Clase | Train | Val | Test (Kaggle) |
|---|---|---:|---:|---:|---:|
| `Vai de pielea mea` (HAM-like) | Imagini dermatoscopice 130x100 px (leziuni cutanate) | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | 5 107 | 902 | 2 003 |
| `You're on candid camera` | Fete aliniate 100x100 px (emotii) | 7 (`1..7`: Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral) | 8 868 | 1 566 | 3 068 |

Cerintele enuntului (rezolvate in notebook):
- **3.1** Vizualizarea *augmentarilor* (transformari aplicate pe imagini in timpul antrenarii) — *1 p*
- **3.2** Arhitectura **MLP** (*Multi-Layer Perceptron* — retea complet conectata) cu *ablation* (studiu comparativ) pe `Dropout` — *1.5 p*
- **3.3** Arhitectura **CNN** (*Convolutional Neural Network* — retea convolutionala) cu *ablation* pe `BatchNorm` si tipuri de augmentari — *1.5 p*
- **3.4** *Finetuning* (reantrenare a unui model preantrenat) pe **ResNet-18** si **MobileNet-V2** — *2 p*
- **3.5** Ablatii: *Dropout*, *BatchNorm*, augmentari, *imbalance handling* (tratarea dezechilibrului), *LR warm-up* (incalzirea ratei de invatare) — *4 p*

---

## Rezultate Kaggle

Submisiile produse de `kaggle_export.py` (modelele `resnet18` + `mobilenet_v2` antrenate in notebook, plus `effnet_b0` antrenat suplimentar prin `kaggle_train_strong.py`):

| Competitie | Fisier submis | Public score | Private score |
|---|---|---:|---:|
| `Vai de pielea mea` | `kaggle_vai_de_pielea_mea_BEST.csv` | **0.58431** | **0.54410** |
| `You're on candid camera` | `kaggle_you_re_on_candid_camera_BEST.csv` | **0.56838** | **0.59966** |

> Metrica: *F1-macro* (medie aritmetica a F1-score-ului per clasa). Pragurile de referinta din enunt pentru *ResNet-18*: **0.77**.

---

## Structura repository-ului

```text
DL-SkinLesion-FaceEmotion-Classification/
├── Tema2-IA-Valeanu-Andrei-331CB.ipynb   # notebook principal (varianta cu output-uri pentru Moodle)
├── tema2_torch.py                        # modul PyTorch reutilizabil (dataset-uri, modele, train, predict)
├── kaggle_export.py                      # ensemble + TTA -> CSV-uri Kaggle
├── kaggle_train_strong.py                # antrenare EfficientNet-B0 (extra pentru scor mai bun)
├── requirements.txt                      # dependente Python
├── docs/
│   └── screenshots/                      # capturi extrase din notebook (vezi mai jos)
├── .gitignore
└── README.md
```

> *Datele* (`*.csv`, imagini, arhive `*.zip`) si *modelele antrenate* (`*.pt`) **NU** sunt incarcate in repo (gitignore) pentru ca depasesc limita Github. Vezi sectiunea [Quick start](#quick-start) pentru cum sa pui datele local.

---

## Modulele principale

### `tema2_torch.py`
Biblioteca PyTorch a proiectului. Contine:
- `DatasetSpec` + functiile `vai_spec()` / `candid_spec()` care detecteaza automat structura de pe disc
- `ImageCsvDataset` — *PyTorch Dataset* peste perechi `(cale_imagine, eticheta)`
- `build_transform(kind, ...)` — augmentari (`none / geom / color / all`)
- Modele: `MLPClassifier`, `SmallCNN` (4 conv + GAP + 2 FC) si `build_finetune('resnet18' | 'mobilenet_v2')`
- `train_model(...)` — *AdamW* + *warm-up* liniar + *cosine annealing*, *early-stop* pe F1-macro
- `predict_proba(... tta=True)` + `predict_ensemble(...)` cu *TTA* (Test Time Augmentation - augmentari la inferenta)

### `kaggle_export.py`
Script standalone care:
1. Detecteaza automat ce modele exista in `models/` (`resnet18`, `mobilenet_v2`, `effnet_b0`)
2. Calculeaza *F1-macro* pe validare pentru fiecare model cu **TTA per-dataset** (`vai`: full geometric, `candid`: doar `hflip` — pentru fete `vflip` strica)
3. Aplica *ensemble* (combinare) cu ponderi exponentiale dupa F1-ul de validare
4. Scrie CSV-urile finale pentru Kaggle

### `kaggle_train_strong.py`
Antrenare suplimentara cu **EfficientNet-B0** (preantrenat ImageNet):
- *WeightedRandomSampler* + *weighted CE* (tratare clase rare: `df` 1.1%, `vasc` 1.4% pe vai; `Fear` 2.3% pe candid)
- *RandAugment* + *RandomErasing* (augmentari moderne agresive)
- 5 epoci *head-only* + 15 epoci *full unfreeze* cu *cosine annealing*
- Salveaza `models/{key}_effnet_b0.pt`, apoi cheama automat `kaggle_export.py`

---

## Capturi din notebook

> Toate capturile de mai jos sunt **output-urile reale** rulate de pe `Tema2-IA-Valeanu-Andrei-331CB.ipynb` (din predarea Moodle), extrase fara modificari.

### 1. Preview-uri din dataset-uri

**`Vai de pielea mea`** - exemple din primele clase (leziuni dermatoscopice):

![Preview vai](docs/screenshots/eda_vai_preview.png)

**`You're on candid camera`** - exemple din emotiile faciale:

![Preview candid](docs/screenshots/eda_candid_preview.png)

### 2. Vizualizarea augmentarilor (cerinta 3.1)

Pentru fiecare clasa, imaginea originala + varianta dupa `aug='all'` (`geom` + `color`):

**Vai** (mole-uri - `flip` H/V + rotatii complete sunt OK, `ColorJitter` blandet ca sa nu schimbe culoarea diagnostica):

![Augmentari vai](docs/screenshots/augmentari_vai.png)

**Candid** (fete - doar `hflip` permis; `vflip` rastoarna fata si strica emotia):

![Augmentari candid](docs/screenshots/augmentari_candid.png)

### 3. Curbe de antrenare MLP (cerinta 3.2)

Loss + accuracy pe parcursul a 6 epoci. Se observa *underfit* puternic (MLP nu are *inductive bias* spatial → F1 ~0.20 pe vai, ~0.30 pe candid):

![MLP history vai](docs/screenshots/mlp_history_vai.png)

![MLP history candid](docs/screenshots/mlp_history_candid.png)

### 4. Curbe de antrenare CNN (cerinta 3.3)

CNN cu 4 straturi convolutionale + GlobalAvgPool + 2 FC, cu `BatchNorm` activ:

![CNN history vai](docs/screenshots/cnn_history_vai.png)

![CNN history candid](docs/screenshots/cnn_history_candid.png)

> Pentru toate matricile de confuzie, tabelele de ablatii (3.5) si curbele de finetuning ResNet-18 / MobileNet-V2 (3.4), deschide notebook-ul direct.

---

## Quick start

### 1. Cloneaza si instaleaza

```bash
git clone https://github.com/AndreiValeanu22/DL-SkinLesion-FaceEmotion-Classification.git
cd DL-SkinLesion-FaceEmotion-Classification

python -m venv .venv
.venv\Scripts\activate    # pe Windows
# source .venv/bin/activate   # pe Linux/Mac

pip install -r requirements.txt
```

### 2. Pune datele local

Repo-ul **nu contine date** (sunt prea mari pentru Github). Trebuie sa pui local urmatoarea structura (un nivel deasupra repo-ului):

```text
TEMA2/
├── DL-SkinLesion-FaceEmotion-Classification/   <- repo-ul clonat
├── train.csv                                   <- pentru vai
├── kaggle_test.csv                             <- pentru vai
├── train/                                      <- imagini vai train
├── kaggle_test/                                <- imagini vai test Kaggle
├── candid_camera/
│   ├── splits/
│   │   ├── train.csv
│   │   ├── local_test.csv
│   │   ├── remote_test.csv                     <- "kaggle test"
│   │   └── norm_stats.json
│   └── DATASET/
│       ├── train/                              <- imagini candid (organizate pe clase)
│       └── test/                               <- imagini candid Kaggle
└── vai-de-pielea-mea.zip                       <- alternativ, arhiva originala
```

### 3. Ruleaza notebook-ul (predare Moodle)

```bash
jupyter notebook Tema2-IA-Valeanu-Andrei-331CB.ipynb
```

Ruleaza celulele de sus in jos. Sectiunea 6 antreneaza *ResNet-18* + *MobileNet-V2* pe ambele dataset-uri (~2-3 ore CPU per dataset, mai putin pe GPU). Salveaza modelele in `models/{key}_{backbone}.pt`.

### 4. (Optional) Antrenare suplimentara EfficientNet-B0 pentru Kaggle

```bash
python kaggle_train_strong.py
```

Antreneaza un *EfficientNet-B0* extra, apoi cheama automat `kaggle_export.py`. Estimat: ~2 ore CPU pentru ambele dataset-uri.

### 5. Genereaza CSV-urile Kaggle

```bash
python kaggle_export.py
```

Detecteaza toate modelele din `models/`, face *ensemble* + TTA si scrie:
- `submissions/kaggle_vai_de_pielea_mea_BEST.csv`
- `submissions/kaggle_you_re_on_candid_camera_BEST.csv`

---

## Metoda pe scurt

| Pas | Tehnica | Detaliu |
|---|---|---|
| **Preprocesare** | `Resize(96x96)` + normalizare ImageNet | Format compact, rapid pe CPU |
| **Augmentari** | `RandomCrop`, `RandomHorizontalFlip`, `ColorJitter`, `GaussianBlur` (`all`); `RandAugment` + `RandomErasing` (extra in `kaggle_train_strong.py`) | Mai blande pentru fete (`vflip` interzis), full pentru piele |
| **Dezechilibru** | `WeightedRandomSampler` + `weighted CrossEntropy` | Compenseaza clasele rare (`df` 1.1%, `Fear` 2.3%) |
| **Optimizator** | `AdamW(lr, weight_decay=1e-4)` | Standard modern |
| **Scheduler** | `LinearWarmup(1 ep)` -> `CosineAnnealing` | Stabilizeaza inceputul, scade lin la final |
| **Strategia de finetuning** | Faza 1: backbone inghetat, antrenez doar capul (lr=1e-3); Faza 2: dezgheata tot (lr=1e-4) | Standard *transfer learning* |
| **Early-stop** | Pastreaza modelul cu cel mai mare F1-macro pe val | Evita overfit |
| **TTA inferenta** | `vai`: identitate + `hflip` + `vflip` + `rot180`; `candid`: identitate + `hflip` | Per-dataset, evita rotirea fetelor |
| **Ensemble** | Medie ponderata exponential de F1-val intre toate modelele | Da pondere mare modelelor bune |

---

## Stack tehnic

- **Python 3.11**
- **PyTorch 2.x** + **TorchVision** (ResNet-18, MobileNet-V2, EfficientNet-B0 preantrenate ImageNet)
- **scikit-learn** (metrici: `f1_score`, `confusion_matrix`)
- **Pillow** (incarcare imagini)
- **NumPy** + **pandas** (manipulare date)
- **matplotlib** (curbe de antrenare, matrici de confuzie)
- **Jupyter Notebook** (raport interactiv)

---

## Nota despre cursoragent

> In commit-uri sau in *git log* poate aparea utilizatorul **`cursoragent`**. Acesta este agentul AI din **Cursor IDE** (Anthropic Claude) care **doar m-a asistat sa pun proiectul pe GitHub** (extragere screenshot-uri, structurare README, ajustari de `requirements.txt` si `.gitignore`). Toata implementarea (notebook + `tema2_torch.py` + arhitecturile + antrenarea + analizele + raportul) este facuta de mine, Valeanu Andrei (331CB).
