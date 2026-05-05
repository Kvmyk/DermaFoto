# DermaVision

Aplikacja wspomagająca analizę zmian skórnych przy użyciu AI (YOLOv8) oraz generująca opisy medyczne (Gemini AI).

## Jak zacząć

Projekt składa się z dwóch części: Backendu (Python/FastAPI) oraz Frontendu (Next.js).

### Krok 1: Konfiguracja

1.  **Pobierz kod:** Sklonuj to repozytorium.
2.  **Klucz API Gemini:**
    *   Zarejestruj się na [Google AI Studio](https://aistudio.google.com/) i pobierz darmowy klucz API.
    *   Wklej go do pliku `backend/.env` (zastąp `twoj_klucz_api_tutaj`).

---

### Krok 2: Trening Modelu (Tylko na PC z GPU - RTX 4060)

Ten krok wykonujesz raz, aby nauczyć AI rozpoznawać zmiany skórne.

1.  Zainstaluj zależności backendu:
    ```bash
    cd backend
    pip install -r requirements.txt
    ```
2.  Przygotuj dane:
    *   Pobierz dataset (np. "Skin Lesion" z Roboflow) w formacie YOLOv8.
    *   Utwórz plik `backend/data.yaml` wskazujący na pobrane zdjęcia.
3.  Uruchom trening:
    ```bash
    python train_model.py
    ```
4.  Po zakończeniu, skopiuj plik `runs/detect/yolov8n_skin/weights/best.pt` do głównego katalogu `backend/` i zmień mu nazwę na `best.pt`.

---

### Krok 3: Uruchomienie Aplikacji (Laptop/PC)

To jest tryb, w którym korzystasz z aplikacji.

#### Backend (Serwer API):
1.  Przejdź do folderu backendu: `cd backend`
2.  Zainstaluj zależności (jeśli nie zrobiono wcześniej): `pip install -r requirements.txt`
3.  Uruchom serwer:
    ```bash
    uvicorn main:app --reload --port 8000
    ```
    *Serwer działa na http://localhost:8000*

#### Frontend (Interfejs):
1.  Otwórz nowy terminal i przejdź do folderu frontendu: `cd frontend`
2.  Zainstaluj zależności: `npm install`
3.  Uruchom aplikację:
    ```bash
    npm run dev
    ```
    *Aplikacja dostępna na http://localhost:3000*

## Użycie
1. Wejdź na `http://localhost:3000`.
2. Zezwól na dostęp do kamery.
3. Zrób zdjęcie zmiany skórnej lub wgraj z dysku.
4. Kliknij "Analizuj obraz".
5. Kliknij na wykryty obszar, aby zobaczyć opis wygenerowany przez AI.

