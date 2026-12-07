# DermaFoto

Aplikacja wspierająca wstępną ocenę zmian skórnych na zdjęciach. Dwuetapowy pipeline uczenia maszynowego lokalizuje zmiany na zdjęciu i klasyfikuje każdą z nich do jednej z 7 kategorii diagnostycznych. Interfejs jest w języku polskim.

> **Zastrzeżenie:** DermaFoto jest prototypem badawczym bez walidacji klinicznej, przeznaczonym do demonstracji. Nie stawia diagnozy i nie zastępuje badania dermatologicznego ani dermatoskopii.

## Wersje repozytorium

Wersja badawcza z 22.09.2026: [`05e82a1`](https://github.com/Kvmyk/DermaFoto/commit/05e82a142740c3e6cb6471562e3d8962a6cc0e87) (`thesis-2026-original`). Bieżące drzewo integruje tę wersję z konfiguracją wdrożeniową z 27.10.2026 (`6e2c5a6`), zachowując wyniki i kod inferencji. Konfiguracja Docker: Python 3.13, Node.js 22, Next.js standalone; nie oznacza to ponownego pomiaru modeli ani potwierdzenia konfiguracji rzeczywistego VPS.

## Architektura

```
zdjęcie ──► Stage A: detekcja (YOLOv8, best.pt) ──► ramki zmian
                                                     │ crop każdej ramki
                                                     ▼
            Stage B: klasyfikacja (ensemble ConvNeXt-Small + EfficientNet-B3) ──► top-3 na zmianę
```

- **Stage A: detekcja:** YOLOv8 trenowany na ISIC 2018 Task 1 (maski segmentacyjne -> boxy). Brak wykrycia daje `global_uncertain=true`.
- **Stage B: klasyfikacja:** 7 klas z HAM10000/ISIC 2019/PAD-UFES-20: `melanoma`, `basal_cell_carcinoma`, `actinic_keratoses`, `benign_keratosis_like`, `dermatofibroma`, `melanocytic_nevus`, `vascular_lesion`. Backend wymienny (`yolo` / `efficientnet` / `ensemble`). Kandydat wdrożeniowy to ensemble **ConvNeXt-Small + EfficientNet-B3** z wagami 0,5/0,5, wytrenowany na podziale grupowanym po `lesion_id`.
- **Niepewność:** wynik jest oznaczany jako niepewny, gdy pewność < `DERMAVISION_CLASSIFICATION_THRESHOLD` (0,509 w konfiguracji `.env.example`) lub margines top-1/top-2 < `DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD` (0,1).

### Skuteczność

Podstawowy zbiór testowy: 1220 zdjęć po kontroli wycieku i odrzuceniu zdjęć o nieznanym identyfikatorze zmiany. Podział grupowano według zmian; kontrola duplikatów nie gwarantuje wykluczenia wszystkich przecieków. Wyniki testowe wykorzystywano również przy wyborze konfiguracji, więc ocena ma charakter eksploracyjny i wymaga niezależnego potwierdzenia. Pełny dziennik ośmiu eksperymentów jest w [`TODO.md`](TODO.md), surowe wyniki w [`results/`](results/), a porównanie z literaturą w [`RESEARCH.md`](RESEARCH.md).

| Metryka | Wynik |
|---|---|
| Accuracy, 7 klas, pełne pokrycie | 76,9% |
| Balanced accuracy | 77,6% |
| **Accuracy przy pokryciu 90,1%** (eksperymentalne odrzucanie wyników o niskiej pewności) | **81,5%** |
| **Balanced accuracy przy pokryciu 90,1%** | **82,8%** |
| Czułość na czerniaka | 0,877 |
| AUROC MEL/BCC wobec pozostałych kategorii | 0,933 |
| Trafność decyzji MEL/BCC wobec pozostałych kategorii | 85,5% |

Dla pary wdrożeniowej trafność wynosi **82,3% (316/384) na podzbiorze HAM10000**, **72,8% (534/734) na pozostałych zdjęciach ISIC 2019** oraz **86,3% (88/102) na PAD-UFES-20**. Przypisanie HAM10000 oparto na zakresie identyfikatorów ISIC; wymaga ono potwierdzenia metadanymi. Wyniki 85,7% i 74,2% dotyczą zestawu trzech modeli E8, nie pary wdrożeniowej.

Aplikacja nie odrzuca predykcji o niskiej pewności, lecz pokazuje ostrzeżenie. Przy progu 0,509 i marginesie 0,1 oznaczono 134/1220 zdjęć (11,0%); trafność wśród pozostałych wyniosła 81,7%.

W pierwotnym podziale 637/1028 zdjęć testowych (62%) należało do zmian obecnych również w części uczącej lub walidacyjnej. Po zmianie protokołu trafność wyniosła 72,6% zamiast 84,2%, lecz zmienił się również zbiór testowy; nie można całej różnicy przypisać wyciekowi. Szczegóły i niezależne potwierdzenie tego efektu w [`RESEARCH.md`](RESEARCH.md).

| Część | Technologia | Port |
|---|---|---|
| `backend/` | FastAPI, Ultralytics, PyTorch/timm | 8000 |
| `frontend/` | Next.js 16 (App Router), React 19, Tailwind CSS v4 | 3000 |

Plan rozwoju i pełny dziennik eksperymentów: [`TODO.md`](TODO.md). Zakres projektu to Stage A + B. Planowany wcześniej Stage C (choroby rozlane) został porzucony 2026-09-13.

## Uruchomienie lokalne

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Wagi modeli muszą leżeć w `backend/`: `best.pt` (Stage A) oraz checkpointy Stage B wskazane w `.env`. Brak pliku detektora skutkuje odpowiedzią 503; brak wag klasyfikatora umożliwia zwrócenie samych ramek bez klasyfikacji. Uszkodzone wagi mogą uniemożliwić start.

Konfiguracja idzie przez `backend/.env`, którego nie ma w repozytorium. Skopiuj wzór i dostosuj:

```bash
cp backend/.env.example backend/.env
```

Prefiks `DERMAVISION_` zostaje z poprzedniej nazwy projektu, żeby nie psuć istniejących wdrożeń. Zawartość wzoru:

```
DERMAVISION_DETECTION_MODEL_PATH=best.pt
DERMAVISION_DETECTION_THRESHOLD=0.45
DERMAVISION_CLASSIFICATION_BACKEND=ensemble
DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS=best_cn42_run6.pt,best_efficientnet_b3_run5.pt
DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS=0.5,0.5
DERMAVISION_CLASSIFICATION_THRESHOLD=0.509
DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD=0.1
```

### Frontend

```bash
cd frontend
npm install
npm run dev     # http://localhost:3000
```

`NEXT_PUBLIC_API_BASE_URL` wskazuje backend (domyślnie `http://localhost:8000`). Szczegóły struktury i design systemu: [`frontend/README.md`](frontend/README.md).

### Docker

```bash
docker compose up --build
```

Frontend odwołuje się do `/api`, a Next.js przepisuje te żądania na kontener `dermavision-backend:8000`. **`backend/.env` musi istnieć przed uruchomieniem**, bo `docker-compose.yml` wskazuje go w `env_file`; jeśli go nie ma, komenda kończy się błędem. Skopiuj wzór: `cp backend/.env.example backend/.env`.

## Użycie

1. Otwórz `http://localhost:3000` i zezwól na dostęp do aparatu (wymaga `localhost` lub HTTPS).
2. Ustaw zmianę w ramce i naciśnij **Zrób zdjęcie** albo wybierz gotowe zdjęcie przyciskiem **Galeria** / **Wybierz z urządzenia**. Na telefonie oba przyciski są w dolnym pasku, w zasięgu kciuka. Zdjęcie z aparatu jest przycinane do ramki.
3. Sprawdź jakość zdjęcia i naciśnij **Analizuj zdjęcie**.
4. Wynik pokazuje zdjęcie z numerowanymi ramkami, zalecenie według najwyższego poziomu ryzyka (wysokie / podwyższone / niskie), a dla każdej zmiany: kategorię, kod ICD-10, pewność modelu i inne możliwe kategorie. Kliknięcie ramki lub opisu podświetla zmianę.

### Testy

```bash
cd backend
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

13 testów backendu (w tym health check): kontrakt odpowiedzi, reguły oznaczania niepewności (próg pewności i margines między dwiema najlepszymi klasami), zachowanie przy brakujących wagach, przycinanie ramki do granic zdjęcia i odrzucanie błędnej konfiguracji zestawu. Modele są atrapami, więc testy nie wymagają wag, GPU ani PyTorcha. Nie mówią nic o jakości klasyfikacji - od tego są pomiary w [`results/`](results/).

## API

| Metoda | Ścieżka | Opis |
|---|---|---|
| GET | `/` | Health check |
| POST | `/analyze` | `multipart/form-data` z polem `file` -> `AnalysisResponse` |

`AnalysisResponse`: `mode`, `uncertain`, `global_uncertain`, `reasons`, `threshold`, `detections[]` (każda z `label`, `confidence`, `box` [x1, y1, x2, y2] w pikselach i `top_predictions` top-3), `top_predictions`.

## Trening modeli

Skrypty w `backend/colab/` uruchamia się na Google Colab z GPU. Każdy pobiera dane z Kaggle, więc wymaga tokenu `/root/.kaggle/kaggle.json`. Indeks skryptów i instrukcje: [`backend/colab/README.md`](backend/colab/README.md). Wytrenowane wagi kopiuje się do `backend/`. Ścieżki robocze na Colabie/Drive (`dermavision_cls_repair`) zachowują starą nazwę, żeby pasowały do istniejących danych.

Zbiory danych, ich licencje (większość CC BY-NC, czyli tylko użycie niekomercyjne) i wymagane cytowania: [`DATASETS.md`](DATASETS.md).

## Projekt

Projekt nazywał się wcześniej DermaVision (zmiana nazwy 2026-09-13). Stara nazwa została tylko w identyfikatorach technicznych: zmiennych `DERMAVISION_*`, nazwach kontenerów w `docker-compose.yml` i ścieżkach roboczych Colaba.

## Znane ograniczenia

- Stage A słabo wykrywa zmiany naczyniowe (`vascular_lesion`). Brak wykrycia nie oznacza braku zmiany.
- Stage B myli znamię z czerniakiem w obie strony: 5,8% czerniaków bierze za znamię, a 17,3% znamion za czerniaka. Flaga niepewności w UI łapie część tych przypadków, ale nie wszystkie.
- **Podana skuteczność dotyczy samego Stage B na gotowych kadrach ze zbioru, nie całego potoku.** W aplikacji klasyfikator dostaje wycinek z ramki narysowanej przez Stage A, który bywa ciaśniejszy niż kadry treningowe. Skuteczność end-to-end nie została zmierzona na niezależnym zbiorze i nie można jej wywnioskować z tych wartości.
- Wielokrotne użycie zasadniczego podziału testowego i jego podzbiorów może prowadzić do optymizmu selekcji. Przedział ufności dla accuracy wynosi ±2,3 pp, a sam wybór ziarna losowego daje 2 pp rozrzutu.
- Dane treningowe to głównie zdjęcia dermatoskopowe. Nie oceniono skuteczności według fototypu; wyniki na 102 zdjęciach telefonicznych nie pozwalają ocenić skuteczności wykrywania czerniaka w tej modalności. Nie przeprowadzono niezależnej walidacji zewnętrznej.
- Backend nie ogranicza rozmiaru przesyłanego pliku (walidacja jest tylko po stronie przeglądarki), a CORS dopuszcza dowolne pochodzenie żądania. Do użytku poza demonstracją wymaga to zmiany.
