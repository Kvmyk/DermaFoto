# PLAN_DETEKCJA (stan na teraz)

## Cel na teraz
- Priorytet: uruchomić **Stage A = detekcja zmian + boxy**.
- `best.pt` z HAM10000 traktujemy jako klasyfikator (Stage B), nie jako model boxów.
- Najpierw stabilna lokalizacja zmian, potem dopinanie klasyfikacji per zmiana.

## Co już jest
- Backend i frontend działają na portach:
  - backend: `8000`
  - frontend: `3000`
- W backendzie jest logika `global_uncertain`, ale do prawdziwego Stage A potrzebny jest osobny model detekcyjny.
- Gotowy skrypt treningowy Stage A jest zapisany w repo:
  - `backend/colab/train_stage_a_detect_colab.py`

## Plan działania (najbliższe kroki)
1. Zbudować dataset detekcyjny YOLO (`lesion` = klasa 0).
2. Dodać healthy negatives (zdjęcia zdrowej skóry + puste etykiety `.txt`).
3. Odpalić trening Stage A w Colab na skrypcie:
   - `backend/colab/train_stage_a_detect_colab.py`
4. Wybrać `best.pt` po metrykach i testach wizualnych boxów.
5. Podpiąć nowy model do backendu jako Stage A.
6. Potem dopiero łączyć z klasyfikacją Stage B (HAM10000) per crop.

## Wymagany format datasetu (YOLO detect)
- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`
- Każdy plik etykiety: `class x_center y_center width height` (znormalizowane 0..1)
- Dla zdrowej skóry: puste pliki etykiet (`.txt`)

## Datasety do połączenia (rekomendowane)
- Stage A (detekcja):
  - ISIC 2018 Task 1 (maski -> konwersja do bbox)
  - PH2 (uzupełnienie / sanity-check)
  - własne healthy-negative (konieczne)
- Stage B (później, klasyfikacja):
  - HAM10000 (obecny punkt startowy)
  - opcjonalnie: PAD-UFES-20, BCN20000, DDI, SCIN

## Kryteria akceptacji Stage A
- Model zwraca boxy na realnych zdjęciach zmian.
- Znacząco mniej fałszywych detekcji na zdrowej skórze.
- Backend zwraca:
  - `detections[]` gdy zmiana wykryta,
  - `global_uncertain=true` gdy brak wiarygodnej detekcji.

## Następny krok po Stage A
- Wpięcie klasyfikacji Stage B na cropach z boxów Stage A.
- Progi `CLS_CONF_MIN` i `CLS_MARGIN_MIN` dla polityki `niepewne`.
