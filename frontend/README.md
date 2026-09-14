# DermaFoto: frontend

Interfejs Next.js (App Router, React 19, Tailwind CSS v4) do wstępnej oceny zmian skórnych. Komunikuje się z backendem FastAPI przez endpoint `POST /analyze`.

## Uruchomienie

```bash
npm install
npm run dev     # http://localhost:3000
npm run build   # build produkcyjny
npm run lint    # ESLint
```

Zmienna środowiskowa `NEXT_PUBLIC_API_BASE_URL` wskazuje backend (domyślnie `http://localhost:8000`). W `docker-compose.yml` ustawiona na `/api`, a `next.config.ts` przepisuje `/api/*` na kontener `backend:8000`.

Aparat w przeglądarce działa tylko w kontekście `localhost` lub HTTPS. Bez dostępu do aparatu interfejs pokazuje komunikat i nadal pozwala przesłać zdjęcie.

## Przepływ

1. **Zdjęcie:** aparat z kwadratową ramką kadru (zdjęcie jest przycinane do ramki) albo wybór pliku (JPEG/PNG/WebP, do 15 MB, także przeciągnięcie na podgląd). Przyciski akcji:
   - telefon (< 640 px): stały dolny pasek w zasięgu kciuka, duża migawka (76 px) na środku i przycisk **Galeria** obok. Gdy aparat jest niedostępny, pasek zamienia się w jeden szeroki przycisk **Wybierz zdjęcie z galerii**. Strona dostaje dolny padding przez `body:has([data-mobile-actions])` w `globals.css`, więc pasek nie zasłania treści;
   - tablet i desktop: dwa duże przyciski (`size="xl"`, 56 px) pod podglądem aparatu.
2. **Sprawdzenie:** podgląd, lista kontrolna jakości zdjęcia, wysłanie do analizy.
3. **Wynik:** zdjęcie z numerowanymi ramkami wykrytych zmian, podsumowanie z zaleceniem według najwyższego poziomu ryzyka, karta dla każdej zmiany (nazwa PL/łacińska, ICD-10, pewność modelu z progiem, inne możliwości z top-3), ostrzeżenie o niepewności, wydruk.

## Struktura

```
app/
  layout.tsx            fonty (IBM Plex), metadane, lang="pl"
  page.tsx              Server Component: header + workflow + stopka
  globals.css           tokeny design systemu (@theme)
components/
  site-header.tsx, site-footer.tsx   nazwa DermaFoto (bez ikony), stopka
  ui/button.tsx         warianty primary/secondary/ghost, rozmiary md/lg/xl
  analysis/
    analysis-workflow.tsx   stan przepływu i wywołanie API (client)
    capture-step.tsx        aparat, upload, wskazówki, ABCDE
    review-step.tsx         podgląd i lista kontrolna
    report-step.tsx         podsumowanie, niepewność, karty zmian
    annotated-image.tsx     ramki detekcji (pozycje w %)
    lesion-card.tsx, risk-badge.tsx, confidence-meter.tsx, step-indicator.tsx, abcde-guide.tsx
hooks/use-camera-zoom.ts    zoom sprzętowy (MediaStreamTrack)
lib/
  types.ts              typy odpowiedzi API (odzwierciedlają Pydantic w backend/main.py)
  lesion-classes.ts     słownik 7 klas: nazwy, ICD-10, poziom ryzyka, opisy, zalecenia
  capture.ts            kadrowanie do ramki, walidacja plików
  api.ts                klient /analyze z komunikatami błędów po polsku
```

## Design system

Tokeny w `app/globals.css`, używane jako klasy Tailwind (`bg-canvas`, `text-ink-muted`, `border-line`, `bg-brand`, `text-risk-high` itd.):

- **canvas / surface / line**: jasne, chłodne, lekko niebieskie tło i powierzchnie kart
- **ink / ink-muted / ink-subtle**: hierarchia tekstu (granatowy grafit)
- **brand**: akcent błękitny `#1e6bb8` (akcje główne, człon „Foto” w nazwie); biały tekst na nim ma kontrast 5,4:1 (WCAG AA)
- **viewer**: ciemne, granatowe tło pod podglądem aparatu i zdjęciem
- **risk-high / risk-moderate / risk-low**: wyłącznie znaczenie kliniczne. Niskie ryzyko jest celowo neutralne (slate), nie zielone
- **caution**: niepewność wyniku

Poziomy ryzyka klas są zdefiniowane w `lib/lesion-classes.ts`: wysokie `melanoma`, `basal_cell_carcinoma`; podwyższone `actinic_keratoses`; niskie pozostałe. Nieznana etykieta z API jest traktowana jako ryzyko podwyższone.

## Teksty

Teksty w interfejsie są pisane prostym językiem, w drugiej osobie, bez żargonu tam, gdzie się da, i bez półpauz ani pauz (tylko zwykły łącznik `-`). Opisy klas i zalecenia są w `lib/lesion-classes.ts`, pozostałe teksty w komponentach.
