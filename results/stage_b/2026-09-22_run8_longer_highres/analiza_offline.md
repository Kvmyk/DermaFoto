# Run 8 - analiza offline (2026-09-22)

Policzone lokalnie z `logits_cache/`, `test_predictions.csv` i `val_predictions.csv` tego runu
oraz z `test_predictions.csv` runu 6. Nic nie było trenowane ponownie.
Test podstawowy n=1217 (run 6 miał 1220: kontrola wycieku przeliczona na zbiorze 640 px znalazła
13 duplikatów zamiast 12 i 62 pacjentów PAD zamiast 60).

## 1. Błąd w skrypcie runu 8: B3 oceniony w złej rozdzielczości

Skrypt dał modelom runu 6 kopię zbioru w 448 px (rozdzielczość, w której były uczone), ale B3
w parze runu 8 to ten sam plik i dostał zbiór 640 px. Ten sam checkpoint:

| B3 | Accuracy | Balanced | Czułość czerniaka |
|---|---|---|---|
| zbiór 448 px | 0,7494 | 0,7585 | 0,8615 |
| zbiór 640 px | 0,7362 | 0,7496 | 0,8308 |

**-1,3 pp accuracy i -3,1 pp czułości czerniaka wyłącznie z rozdzielczości zapisu zdjęć.**
To osobny wynik wart odnotowania: model jest wrażliwy na przetwarzanie wstępne, nie tylko na dane.

Poprawka: `--data-dir` powinien być dobierany per model według `imgsz` w checkpoincie, a nie
według tego, czy nazwa zaczyna się od `run6_`.

## 2. Zestawy modeli (test podstawowy, n=1217)

| Zestaw | Accuracy | Balanced | Czerniak | mel→nev | nev→mel |
|---|---|---|---|---|---|
| cn8 sam | 0,7666 | 0,7623 | 0,8000 | 32 | 34 |
| B3 sam (448 px) | 0,7494 | 0,7585 | 0,8615 | 19 | 50 |
| cn42 sam (run 6) | 0,7732 | 0,7830 | 0,8462 | 20 | 37 |
| **cn42+b3 (run 6, wdrożeniowy)** | 0,7707 | 0,7785 | **0,8769** | **15** | 43 |
| cn8+b3 (para runu 8, poprawiona) | 0,7781 | 0,7846 | 0,8500 | 22 | 41 |
| cn8+cn42 | 0,7823 | 0,7788 | 0,8538 | 24 | **36** |
| **cn8+cn42+b3** | **0,7888** | **0,7905** | 0,8731 | 20 | 39 |
| cn8 + 3 ziarna runu 6 | 0,7823 | 0,7843 | 0,8500 | 23 | 42 |
| cn8 + 3 ziarna + b3 | 0,7806 | 0,7845 | 0,8577 | 21 | 43 |

**Zestawianie nasyca się na trzech modelach.** Cztery i pięć są gorsze, bo ziarna runu 6 są
wzajemnie skorelowane i rozcieńczają zestaw.

**`cn8` sam jest gorszy od `cn42` sam** (0,7666 wobec 0,7732). Run 8 nie wytrenował lepszego
modelu, tylko inny; jego wartość to różnorodność błędów, nie jakość.

## 3. Wybór na walidacji (czysta, n=1336) i porównania sparowane

| Kandydat | val acc | val bal | val score |
|---|---|---|---|
| para run 6 | 0,7784 | 0,8032 | 0,7908 |
| para run 8 poprawiona | 0,7837 | 0,7933 | 0,7885 |
| **cn8+cn42** | **0,8024** | 0,8026 | **0,8025** |
| trzy modele | 0,7949 | 0,8076 | 0,8013 |

Wobec pary z runu 6, bootstrap sparowany na 4000 losowań (test podstawowy):

| Zestaw | accuracy | balanced | czułość czerniaka | mel→nev | nev→mel |
|---|---|---|---|---|---|
| para run 8 popr. | +0,74 pp (p=0,320) | +0,61 pp (p=0,536) | -2,69 pp (p=0,097) | **+2,69 pp (p=0,002)** | -0,80 pp (p=0,595) |
| cn8+cn42 | +1,15 pp (p=0,125) | +0,03 pp (p=0,926) | -2,31 pp (p=0,161) | **+3,46 pp (p<0,001)** | **-2,81 pp (p=0,027)** |
| **trzy modele** | **+1,81 pp (p=0,003)** | **+1,20 pp (p=0,012)** | -0,38 pp (p=0,895) | **+1,92 pp (p=0,012)** | -1,61 pp (p=0,185) |

**Zestaw trzech modeli to pierwsza istotna poprawa accuracy w projekcie od runu 3**, i jedyna,
która nie kosztuje czułości czerniaka. Łamie natomiast przyjęte ograniczenie dwóch modeli.

## 4. Tryb selektywny (próg pewności z czystej walidacji)

| Zestaw | pełne pokrycie | przy ~90% pokrycia |
|---|---|---|
| para run 6 | 0,7707 / 0,7785 | **0,8168 / 0,8299** przy 90,1% |
| para run 8 popr. | 0,7781 / 0,7846 | 0,8110 / 0,8239 przy 91,3% |
| cn8+cn42 | 0,7823 / 0,7788 | 0,8176 / 0,8192 przy 90,6% |
| **trzy modele** | 0,7888 / 0,7905 | **0,8233 / 0,8314** przy 91,6% |

## 5. Rozbicie na zbiory źródłowe (zestaw trzech modeli)

Skrypt tego nie pokazał, bo `dedupe_samples` w runie 6 daje pierwszeństwo źródłu `isic2019`,
więc wszystkie zdjęcia HAM10000 mają etykietę źródła `isic2019`. Rozdzielone tutaj po zakresie
identyfikatorów ISIC (24306-34320). **Do potwierdzenia listą `image_id` z `HAM10000_metadata.csv`
przed użyciem w pracy.**

| Podzbiór | n | Accuracy | Balanced | Klas |
|---|---|---|---|---|
| **HAM10000** | 384 | **0,8568** | **0,8500** | 7 |
| ISIC 2019 / BCN20000 | 731 | 0,7415 | 0,7123 | 7 |
| PAD-UFES-20 (telefon) | 102 | 0,8725 | 0,7746 | 4 |

To wyjaśnia wszystkie liczby projektu: **na dystrybucji HAM10000, tej samej, na której zwycięzca
ISIC 2018 raportuje 0,885 balanced, ten system ma 0,850** - bez metadanych i na podziale
grupowanym po zmianach. Spadek wyniku łącznego bierze się z BCN20000, czyli zdjęć „in the wild",
które w ISIC 2019 zwaliły wyniki całego pola z 0,885 na 0,636.

## 6. Co dała każda z czterech dźwigni runu 8

| Dźwignia | Efekt |
|---|---|
| Dłuższy trening (28k próbek, 45 epok) | Najlepsza epoka i tak wypadła na 9 (5,0 przejścia). Accuracy rosło do epoki 21, ale balanced spadało, więc kryterium `score` wybrało wcześniejszą. **Bez zysku** |
| Zbiór 640 px, trening 448 px | Bez mierzalnego zysku; dla B3 ocenianego w tej rozdzielczości wręcz strata **Bez zysku** |
| Wykładnik losowania 0,7 + cRT | +1,1 pp na walidacji, stracone na teście: luka walidacja-test -3,3 pp, największa w projekcie. Kalibracja rozjechana (ECE 0,113 wobec 0,081 dla cn42) **Bez zysku, pogorszona kalibracja** |
| Czyszczenie etykiet (1558 zdjęć, 3%) | Odrzuciło 213 czerniaków; `mel→nev` wzrósł o 4,6 pp (p<0,001), a czułość czerniaka samego cn8 spadła o 4,6 pp wobec cn42. **Prawdopodobnie zaszkodziło** |

Wniosek metodologiczny: czyszczenie etykiet metodą „model pewnie mówi co innego" nie odróżnia
błędnej etykiety od trudnego, ale poprawnego przypadku. W klasach, w których liczą się przypadki
nietypowe (czerniak), usuwa dokładnie te przykłady, na których trzeba się nauczyć.

Zaskoczenie po stronie cRT: wygrał wykładnik **1,0**, czyli pełne zbalansowanie, przy cechach
uczonych przy 0,7. To zgadza się z tezą Kanga i in. o rozdzieleniu uczenia cech od klasyfikatora,
tylko w odwrotnym układzie, niż podpowiadała intuicja.

Ciekawostka z czyszczenia: rogowacenie słoneczne uderzyło w zabezpieczenie 10% na klasę
(237 z 2476), czyli mechanizm chciał wyrzucić go jeszcze więcej. Niezależne potwierdzenie, że to
właśnie tam etykiety są najmniej pewne.
