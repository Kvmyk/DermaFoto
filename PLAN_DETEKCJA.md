# Plan: Migracja DermaVision z klasyfikacji na detekcjê wielu zmian

## 1. Zamro¿enie aktualnej wersji
- Oznacz obecn¹ wersjê jako baseline (`classification-only`).
- Zapisz metryki startowe: czas inferencji, UX, skutecznoœæ top-1.

## 2. Definicja celu modelu
- Cel v1 detekcji: `1 klasa = lesion` (lokalizacja ka¿dej zmiany).
- Cel v2 klasyfikacji: klasy chorób dla ka¿dego wykrytego obszaru.
- Kryteria sukcesu:
  - detekcja: `mAP50`, recall,
  - segmentacja: IoU/Dice,
  - end-to-end: poprawna lokalizacja + sensowna klasa + czas odpowiedzi.

## 3. Dane: sourcing i przygotowanie
- Lokalizacja (det/seg):
  - ISIC 2018 Task 1 (maski zmian).
- Klasyfikacja typu zmiany:
  - HAM10000 (7 klas) + opcjonalnie kolejne Ÿród³a.
- Dane zdrowej skóry:
  - osobna klasa/fallback do redukcji fa³szywych alarmów.
- Standaryzacja:
  - spójne nazewnictwo klas,
  - usuniêcie duplikatów,
  - split `train/val/test` na poziomie pacjenta (jeœli mo¿liwe), bez leakage.

## 4. Konwersja anotacji
- ISIC maski -> YOLO-seg (lub maski natywne, zale¿nie od frameworku).
- Opcjonalnie maski -> boxy (YOLO-detect), jeœli potrzebny prostszy wariant.
- Skrypt waliduj¹cy poprawnoœæ anotacji (puste maski, poza obrazem, b³êdne klasy).

## 5. Architektura modeli (2-stage)
- Stage A: YOLOv8-seg (`lesion` vs background) do wykrycia wielu zmian.
- Stage B: classifier per crop (YOLOv8-cls / EfficientNet / ConvNeXt) na wyciêtych zmianach.
- Powód: stabilniejsze i ³atwiejsze do debugowania ni¿ podejœcie all-in-one.

## 6. Trening Stage A (lokalizacja)
- Augmentacje: flip, rotate, color jitter, blur, random scale.
- Monitoring: mAP/recall + wizualna kontrola predykcji.
- Wybór checkpointu: nie tylko top mAP, ale te¿ stabilnoœæ recall.

## 7. Trening Stage B (klasyfikacja)
- Wejœcie: cropy zmian z Stage A (plus GT cropy do bootstrapu).
- Balans klas: class weights / oversampling.
- Logika niepewnoœci: threshold na confidence + opcja `uncertain`.

## 8. Pipeline inferencji end-to-end
- Krok 1: segmentacja/detekcja wielu zmian.
- Krok 2: crop ka¿dej zmiany.
- Krok 3: klasyfikacja ka¿dego cropa.
- Krok 4: wynik JSON:
  - `lesions: [{mask/box, class, conf_localize, conf_classify, uncertain}]`
  - globalne ostrze¿enie, gdy jakoœæ niska.

## 9. Zmiany backend (FastAPI)
- Utrzymaj jeden endpoint `/analyze`.
- Dodaj pola:
  - `mode: "detection"`,
  - `lesions[]` zamiast starego `detections[]`,
  - `top_predictions` per lesion.
- Konfiguracja przez `.env`:
  - progi confidence,
  - œcie¿ki modeli Stage A/B,
  - max liczba zmian na obraz.

## 10. Zmiany frontend (UX)
- Overlay wielu boxów/masek.
- Panel wyników: lista zmian (1..N), ka¿da z klas¹ i confidence.
- Stan `niepewny` dla konkretnej zmiany.
- Responsywny viewport + klikniêcie zmiany podœwietla wpis w panelu.

## 11. Ewaluacja i bezpieczeñstwo
- Metryki osobno dla lokalizacji i klasyfikacji.
- Testy na zdjêciach z telefonu (inne domeny ni¿ dermoskopia).
- Kontrola b³êdów krytycznych: false negatives i overcalling.
- Obowi¹zkowy disclaimer medyczny i rekomendacja konsultacji.

## 12. Wdro¿enie etapami
- Milestone 1: tylko Stage A (lokalizacja zmian).
- Milestone 2: Stage A + Stage B + uncertain threshold.
- Milestone 3: tuning progów i UX na realnych zdjêciach.

## 13. Kolejnoœæ prac implementacyjnych
1. Skrypty konwersji ISIC masek do formatu treningowego.
2. Trening YOLOv8-seg na Colab.
3. Integracja segmentacji w backendzie.
4. Trening klasyfikatora per crop.
5. Integracja 2-stage w `/analyze`.
6. Finalny tuning progów i UI.
