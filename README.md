# DermaFoto

Aplikacja wspierająca wstępną ocenę zmian skórnych na zdjęciach. Dwuetapowy pipeline uczenia maszynowego lokalizuje zmiany na zdjęciu i klasyfikuje każdą z nich do jednej z 7 kategorii diagnostycznych. Interfejs jest w języku polskim.

> **Zastrzeżenie:** DermaFoto jest narzędziem poglądowym, nie wyrobem medycznym. Nie stawia diagnozy i nie zastępuje badania dermatologicznego ani dermatoskopii.

## Architektura

```
zdjęcie ──► Stage A: detekcja (YOLOv8, best.pt) ──► ramki zmian
                                                     │ crop każdej ramki
                                                     ▼
            Stage B: klasyfikacja (ensemble EfficientNet-B3 + ConvNeXt-Tiny) ──► top-3 na zmianę
```

- **Stage A: detekcja:** YOLOv8 trenowany na ISIC 2018 Task 1 (maski segmentacyjne -> boxy). Brak wykrycia daje `global_uncertain=true`.
- **Stage B: klasyfikacja:** 7 klas z HAM10000/ISIC 2019/PAD-UFES-20: `melanoma`, `basal_cell_carcinoma`, `actinic_keratoses`, `benign_keratosis_like`, `dermatofibroma`, `melanocytic_nevus`, `vascular_lesion`. Backend wymienny (`yolo` / `efficientnet` / `ensemble`). Produkcyjnie działa ensemble B3 + ConvNeXt-Tiny 0,5/0,5. Na teście bez wycieku po `lesion_id` (zdjęcia zmian, których model nie widział w treningu): AUROC złośliwe/łagodne ~0,91, czułość na czerniaka ~0,78. Wcześniej podawane 84,2% accuracy i 0,88 czułości były zawyżone przez wyciek (szczegóły w `TODO.md`).
- **Niepewność:** wynik jest oznaczany jako niepewny, gdy pewność < `DERMAVISION_CLASSIFICATION_THRESHOLD` (0,65) lub margines top-1/top-2 < `DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD` (0,1).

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

Wagi modeli muszą leżeć w `backend/`: `best.pt` (Stage A) oraz checkpointy Stage B wskazane w `.env`. Brakujące modele nie blokują startu, ale `/analyze` zwraca wtedy 503.

Przykładowy `backend/.env` (konfiguracja produkcyjna, nie commitować). Prefiks `DERMAVISION_` zostaje z poprzedniej nazwy projektu, żeby nie psuć istniejących wdrożeń:

```
DERMAVISION_DETECTION_THRESHOLD=0.45
DERMAVISION_CLASSIFICATION_THRESHOLD=0.65
DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD=0.1
DERMAVISION_DETECTION_MODEL_PATH=best.pt
DERMAVISION_CLASSIFICATION_BACKEND=ensemble
DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS=best_efficientnet_b3.pt,best_convnext_tiny.pt
DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS=0.5,0.5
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
docker-compose up
```

Frontend odwołuje się do `/api`, a Next.js przepisuje te żądania na kontener `backend:8000`. Backend czyta konfigurację z `backend/.env`.

## Użycie

1. Otwórz `http://localhost:3000` i zezwól na dostęp do aparatu (wymaga `localhost` lub HTTPS).
2. Ustaw zmianę w ramce i naciśnij **Zrób zdjęcie** albo wybierz gotowe zdjęcie przyciskiem **Galeria** / **Wybierz z urządzenia**. Na telefonie oba przyciski są w dolnym pasku, w zasięgu kciuka. Zdjęcie z aparatu jest przycinane do ramki.
3. Sprawdź jakość zdjęcia i naciśnij **Analizuj zdjęcie**.
4. Wynik pokazuje zdjęcie z numerowanymi ramkami, zalecenie według najwyższego poziomu ryzyka (wysokie / podwyższone / niskie), a dla każdej zmiany: kategorię, kod ICD-10, pewność modelu i inne możliwe kategorie. Kliknięcie ramki lub opisu podświetla zmianę.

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
- Stage B myli znamię z czerniakiem w obie strony: ~15% znamion oznacza jako czerniaka i ~15% czerniaków jako znamię (test bez wycieku). Flaga niepewności w UI łapie część tych przypadków, ale nie wszystkie.
- Wdrożony model Stage B trenowano na podziale bez grupowania po `lesion_id` (val/test z wyciekiem). Nowe modele (runy 1-3 w `TODO.md`) używają podziału grupowanego po zmianach; najlepszy (run 3) nie został jeszcze porównany z produkcją ani wdrożony.
- Dane treningowe to głównie zdjęcia dermatoskopowe jasnej skóry, więc skuteczność na zdjęciach z telefonu i ciemniejszych fototypach może być niższa.
