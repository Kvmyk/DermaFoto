# DermaVision - TODO

## 🔴 Wysokie priorytety

### 1. Rozszerzenie klasyfikacji zmian skórnych
- [ ] Zmienić model z jednej klasy `skin-lesions` na wiele klas:
  - [ ] AZS (Atopowe Zapalenie Skóry)
  - [ ] Czerniak (Melanoma)
  - [ ] Znamię barwnikowe (Nevus)
  - [ ] Łuszczyca (Psoriasis)
  - [ ] Trądzik (Acne)
  - [ ] Inne zmiany skórne
- [ ] Przygotować nowy dataset z etykietami dla każdej klasy
- [ ] Wytrenować model na nowym zbiorze danych
- [ ] Zaktualizować backend do obsługi nowych klas

### 2. Naprawić pozycjonowanie znaczników detekcji na zdjęciu
- [ ] Zmienić stały rozmiar i pozycję na dynamiczną bazując na koordynatach `box`
- [ ] Przeliczyć współrzędniki względem rozmiaru obrazu wyświetlanego na stronie
- [ ] Dodać skalowanie bounding boxów dla różnych rozdzielczości ekranu
- [ ] Przetestować na różnych rozmiarach zdjęć

---

## 🟡 Średnie priorytety

### 3. Poprawa modelu ML
- [ ] Dokończyć trenowanie modelu (więcej epok)
- [ ] Dodać augmentację danych
- [ ] Przetestować na większym zbiorze walidacyjnym

### 4. UI/UX
- [ ] Dodać podgląd wielu detekcji jednocześnie
- [ ] Poprawić responsywność na urządzeniach mobilnych
- [ ] Dodać historię skanów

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
