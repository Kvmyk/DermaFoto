# DermaVision - TODO

## 🔴 Wysokie priorytety

### 1. Rozszerzenie klasyfikacji zmian skórnych
- [x] Zmienić model z jednej klasy `skin-lesions` na wiele klas
- [x] Przygotować nowy dataset z etykietami dla każdej klasy (5 klas: Acne, Chicken Skin, Eczema, Healthy Skin, Psoriasis)
- [ ] Wytrenować model na nowym zbiorze danych (użytkownik musi uruchomić `python train_model.py`)
- [x] Zaktualizować konfigurację treningu (100 epok, 640px rozdzielczość)

### 2. Naprawić pozycjonowanie znaczników detekcji na zdjęciu
- [x] Zmienić stały rozmiar i pozycję na dynamiczną bazując na koordynatach `box`
- [x] Przeliczyć współrzędniki względem rozmiaru obrazu wyświetlanego na stronie
- [x] Dodać skalowanie bounding boxów dla różnych rozdzielczości ekranu
- [x] Dodać ResizeObserver dla automatycznego przeliczania przy zmianach layoutu
- [x] Naprawić obsługę letterboxingu (czarne paski przy object-fit: contain)

---

## 🟢 Niskie priorytety

### 5. Funkcjonalności dodatkowe
- [ ] Eksport wyników do PDF
- [ ] Integracja z kalendarzem lekarza
- [ ] Tryb offline (cache modelu)

---

## ✅ Ukończone
- [x] Podstawowa integracja z kamerą
- [x] Upload zdjęć z dysku
- [x] Integracja z Gemini AI do opisów
- [x] Linki do ZnanyLekarz
