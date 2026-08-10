# DermaVision

Aplikacja wspomagająca analizę zmian skórnych przy użyciu AI (YOLOv8).

## Jak zacząć

Projekt składa się z dwóch części: Backendu (Python/FastAPI) oraz Frontendu (Next.js).

### Krok 1: Konfiguracja

1.  **Pobierz kod:** Sklonuj to repozytorium.
2.  Zainstaluj zależności backendu:
    ```bash
    cd backend
    pip install -r requirements.txt
    ```

---

### Krok 2: Trening Modelu (Google Colab)

Trening modelu wykonywany jest na Google Colab, nie lokalnie. Skrypty treningowe znajdują się w `backend/colab/`.

1.  Przygotuj dane: pobierz i przygotuj dataset zmian skórnych w formacie YOLOv8.
2.  Uruchom odpowiedni skrypt treningowy (np. `train_ham10000_colab.py`) w środowisku Google Colab.
3.  Po zakończeniu treningu pobierz wytrenowany plik wag i skopiuj go do `backend/` jako `best.pt`.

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
5. Kliknij na wykryty obszar, aby zobaczyć szczegóły wykrycia.

