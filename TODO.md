# DermaFoto: Roadmap i dziennik eksperymentów

> Plan oparty na researchu (datasety, architektury, publikacje) zebranym w sierpniu 2026, uzupełniany na bieżąco wynikami eksperymentów. Projekt nazywał się wcześniej DermaVision (zmiana nazwy 2026-09-13; stara nazwa została w zmiennych `DERMAVISION_*`, nazwach kontenerów i ścieżkach Colaba).

## Aktualny zakres projektu (stan na 2026-09-13)

**Decyzja 2026-09-13: rezygnujemy ze Stage C (choroby rozlane: łuszczyca, AZS/egzema, SCIN). Projekt zostaje przy pipeline'ie Stage A + Stage B.**

- **Stage A (detekcja):** YOLOv8, `backend/best.pt` (produkcja). Znany problem: słabe wykrywanie `vascular_lesion`. Próba naprawy (`train_stage_a_detect_vasc_colab.py`) wycofana, szczegóły niżej.
- **Stage B (klasyfikacja, 7 klas):** ensemble EfficientNet-B3 + ConvNeXt-Tiny, wagi 0,5/0,5, wdrożony na VPS 2026-08-25. Wynik: 84,2% acc, recall czerniaka 0,88, `mel→nev` 14/200, `nev→mel` 27/200. **Uwaga (2026-09-13): te liczby są zawyżone przez wyciek `lesion_id` (głównie dla czerniaka).** Poprawny pomiar (`evaluate_clinical_metrics_colab.py`, podzbiór lesion-clean): AUROC złośliwe ~0,91, recall czerniaka ~0,78, `mel→nev` ~15%, `nev→mel` ~15%. Szczegóły w sekcji „Ocena na tle literatury”. Wcześniejszy audyt z 2026-08-29 był wadliwy metodologicznie. **Retrening na splicie grupowanym po zmianach wykonany 2026-09-13** (ensemble `*_lesiongrouped.pt`: accuracy 72,6%, AUROC złośliwe 0,886, recall czerniaka 0,70 na czystym teście). Nie wdrożony: brakuje porównania z produkcją na tych samych zmianach, a wagi wymagają kalibracji temperaturą w backendzie.
- **Frontend:** przebudowany 2026-09-13 (sekcja 7), tego samego dnia zmiana nazwy na DermaFoto, większe przyciski zdjęcia/galerii i nowe teksty.
- **Stage C:** porzucony. Wszystko, co dotyczy SCIN, nowych klas zapalnych, MedSigLIP/Derm Foundation, `diffuse_predictions` i ograniczenia RAM dla Stage C, zostaje poniżej **wyłącznie jako archiwum researchu**. Nie jest to plan do realizacji. Skrypt `backend/colab/explore_scin_dataset.py` zostaje w repo jako archiwum.

**Następny krok:**
- [x] Uruchomić na Colabie `backend/colab/evaluate_clinical_metrics_colab.py` i wpisać wyniki (2026-09-13, sekcja „Ocena na tle literatury”)
- [x] Przetrenować Stage B na splicie grupowanym po `lesion_id`. Wyciek istotnie zawyżał recall czerniaka (78% vs 91%, p = 0,035), a stary val nie nadaje się do dobierania progów ani kalibracji. Skrypt `backend/colab/train_lesion_grouped_ensemble_colab.py` (2026-09-13), **uruchomiony 2026-09-13** (~3 h na T4, wyniki niżej):
  - split: każda zmiana (`lesion_id` z HAM10000/ISIC 2019 we wspólnej przestrzeni nazw, osobno PAD-UFES-20) trafia do dokładnie jednego z train/val/test; sprawdzane przed treningiem. Val/test po 300 na klasę (wcześniej 200), żeby zawęzić przedziały ufności
  - przepisy bez zmian poza splitem: ConvNeXt-Tiny dokładnie jak w produkcji (224 px, lr 1e-4, warmup 2, jednofazowo); B3 z obecnym poprawionym przepisem (224 px, lr 3e-4, limit 3000 bez duplikatów, pełne wagi klas). **Uwaga:** produkcyjny B3 z 2026-08-13 trenował jeszcze na starym buildzie (limit 1200 z duplikatami), więc dla B3 zmieniają się dwie rzeczy naraz
  - checkpointy z sufiksem `_lesiongrouped` (nie nadpisują produkcji), wznawianie po rozłączeniu Colaba
  - ewaluacja na czystym teście (te same metryki co `evaluate_clinical_metrics_colab.py`), temperature scaling na czystym val, flaga niepewności przed/po kalibracji
  - porównanie z produkcją na podzbiorze „fair” (zmiany niewidziane przez żaden z modeli; podział produkcyjny odtwarzany deterministycznie, zweryfikowane lokalnie, że replay zgadza się co do pliku z faktycznym buildem), sparowany bootstrap dla różnic AUROC / recall czerniaka / accuracy
  - logika podziału, asercja rozłączności, replay, temperatura i porównanie przetestowane lokalnie na syntetycznych danych; sam trening nie (wymaga GPU)
  - kryterium wdrożenia do ustalenia po wynikach: nowy ensemble nie gorszy na podzbiorze fair w AUROC złośliwe i recall czerniaka (CI różnicy nie poniżej zera)
  - **Wyniki runu 1 (2026-09-13, Colab T4), porównanie z produkcją jeszcze NIE policzone** (uruchomione bez `--production-dir`, `comparison_with_production` puste):
    - split: 15 978 zdjęć, rozłączność po zmianach potwierdzona (0/0/0); test n=1421 (178 AK, 304 BCC, 287 BKL, 24 DF, 302 NV, 300 MEL, 26 VASC)
    - trening: B3 train_acc 0,998 vs najlepszy val_acc 0,711 (epoka 26); ConvNeXt najlepszy val_acc 0,707 już w epoce 6, early stop w 14. Silne przeuczenie w obu modelach: zapamiętują zmiany treningowe, słabo uogólniają na nowe
    - ensemble 0,5/0,5, test: **accuracy 0,726 [0,702-0,749]**, balanced acc 0,722, macro F1 0,670, recall czerniaka **0,703** [0,649-0,752], `mel→nev` 53/300 (17,7%), `nev→mel` 35/302 (11,6%); AUROC złośliwe **0,886** [0,868-0,903], pAUC 0,126/0,2, AUROC czerniak 0,918
    - recall per klasa: AK 0,57 (dermatoskopia tylko 0,40, głównie myli z BCC: 38/104), BCC 0,84, BKL 0,67, DF 0,50 (n=24), NV 0,78, MEL 0,70, VASC 1,0
    - progi z czystego val przenoszą się na test (cel 95% -> 94,5%, cel 98% -> 97,7%), w przeciwieństwie do starego splitu. Koszt: 95% czułości na złośliwe = specyficzność 0,545 (45,5 fałszywych alarmów/100 łagodnych)
    - kalibracja: model mocno niedopewny, T = 0,66, ECE test 0,207 -> 0,082. **Bez temperatury flaga niepewności (0,65/0,1) włącza się na 87% zdjęć, więc jest bezużyteczna**; po kalibracji 43% i łapie 78/122 pominiętych nowotworów. Wdrożenie tych wag wymagałoby obsługi temperatury w backendzie albo przestrojenia progów flagi
    - smartfon (PAD, n=164): accuracy 0,81, ale tylko 5 czerniaków, więc bez wniosków dla czerniaka
    - prognoza przed runem ~74% (71-77%), wynik 72,6%: w zakresie
  - [ ] **Skopiować checkpointy `*_lesiongrouped.pt` z `/content/dermavision_lesion_grouped/export` na Drive** (run 1 zapisał je na dysku Colaba, bez `--export-dir`)
  - [ ] Dokończyć porównanie z produkcją: ponowne uruchomienie z `--production-dir` i `--skip-download` (trening pomijany, ~10 min), wpisać podzbiór fair i różnice z bootstrapu
  - [ ] Decyzja o wdrożeniu po porównaniu. Jeśli nowe wagi wygrywają lub remisują: dodać do backendu temperaturę (`T = 0,66`) albo przestroić progi flagi niepewności przed podmianą w `.env`

**Następne eksperymenty (po porównaniu z produkcją, każdy jako osobny plik):**
- [ ] TTA (odbicia i obroty) na gotowych checkpointach `*_lesiongrouped.pt`: bez treningu, szacunkowo +1-2 pp
- [ ] Pakiet przeciw przeuczeniu (diagnoza z runu 1: train 99,7% vs val 71%): weight decay ~0,05, stochastic depth, pionowe odbicia i obroty o 90°, random erasing, mixup/cutmix, mniej epok. Świadomie kilka zmian naraz, bo celują w jedną przyczynę; szacunkowo +2-5 pp
- [ ] Losowanie po zmianach w loaderze (jedno zdjęcie na zmianę na epokę), żeby zmiany z wieloma zdjęciami nie dominowały treningu: szacunkowo +1-3 pp
- [ ] Rogowacenie vs BCC na dermatoskopii (AK recall 0,40, 38/104 jako BCC): sprawdzić po pakiecie przeciw przeuczeniu, czy problem zostaje

Otwarte kierunki w ramach A+B (bez priorytetu):
- [ ] SCC (rak kolczystokomórkowy) jako 8. klasa. Dane są już w ISIC 2019 i PAD-UFES-20, obecne skrypty je odrzucają
- [ ] Walidacja zewnętrzna na DDI (zdjęcia kliniczne, różne fototypy, potwierdzone histopatologicznie)
- [ ] Ślepy test porównawczy z dermatologiem (60-100 zdjęć z testu, te same zdjęcia dla lekarza i modelu)
- [ ] Próg „ryzyka” dobrany pod czułość zamiast argmax w backendzie, jeśli pomiar pokaże akceptowalny koszt w fałszywych alarmach
- [ ] Stage A: ponowna próba poprawy detekcji `vascular_lesion` z losowym rozstrzałem boxów zamiast stałego `WEAK_BOX_FRAC`, z pomiarem wpływu na pozostałe klasy przed wdrożeniem
- [ ] Stage B: ensemble 3-way (B3+B5+ConvNeXt) albo stacking/meta-learner celujący w `nev→mel`
- [ ] Stage B: fuzja metadanych (wiek/płeć/lokalizacja). Wymaga zbierania metadanych w `/analyze` i w UI
- [ ] Dalsza obserwacja wdrożonego ensemble na realnych zdjęciach

---

## 0. Streszczenie decyzji (sierpień 2026, pkt 2 i 4 nieaktualne — Stage C porzucony)

1. **Nie używam popularnego datasetu "Dermnet" z Kaggle.** Zdjęcia pochodzą z dermnetnz.org, którego regulamin **wprost zakazuje** używania ich do trenowania/testowania modeli AI bez płatnej licencji ([dermnetnz.org/image-licence](https://dermnetnz.org/image-licence)). To najwygodniejszy dataset, bo ma gotowe klasy "Psoriasis" i "Atopic Dermatitis", ale prawnie ryzykowny, więc go pomijam.
2. **Główne źródło nowych klas to dataset SCIN** (Google + Stanford Medicine, 2024). Zbierany za zgodą użytkowników, opisywany przez dermatologów, z metadanymi tonu skóry (Fitzpatrick + Monk Scale). Otwarty, dobrze udokumentowany. Zawiera łuszczycę i egzemę/AZS, ale w małych ilościach (patrz sekcja 1).
3. **Zachowuję obecny pipeline detekcja → klasyfikacja dla zmian barwnikowych** (znamiona, czerniak, BCC itd.), bo to się sprawdza i literatura to potwierdza. **Dla łuszczycy/AZS dodaję osobną, równoległą ścieżkę klasyfikacji całego zdjęcia** (bez detekcji boxa), bo to choroby rozlane, a nie pojedyncze, ramkowalne zmiany. Uzasadnienie w sekcji 3.
4. **Model: EfficientNet dla zmian barwnikowych** (dużo danych), **ale dla nowych klas testuję najpierw model fundamentalny Google** (MedSigLIP / Derm Foundation). Jest trenowany pod dermatologię, dostępny za darmo, i przy małych zbiorach historycznie bije klasyczny transfer learning o kilkanaście punktów procentowych. Szczegóły i porównanie w sekcji 3.

---

## 1. Datasety

### Obecny stan projektu
- Stage A (detekcja): ISIC 2018 Task 1 (segmentacja) + PH2, skrypt `backend/colab/train_stage_a_detect_colab.py`
- Stage B (klasyfikacja): HAM10000 (+ ISIC 2019 w wersji "balanced"), 7 klas: `melanocytic_nevus`, `melanoma`, `basal_cell_carcinoma`, `actinic_keratoses`, `benign_keratosis_like`, `dermatofibroma`, `vascular_lesion`

### Kandydaci na nowe dane: ocena licencji

| Dataset | Zawiera łuszczycę/AZS? | Licencja / ryzyko | Decyzja |
|---|---|---|---|
| **SCIN** (Google/Stanford, 2024) | Tak: psoriasis (171 przypadków), eczema/AZS (729 przypadków), zmierzone bezpośrednio na `scin_cases.csv`/`scin_labels.csv` przy progu wagi etykiety ≥0.3 (`backend/colab/explore_scin_dataset.py`) | "SCIN Data Use License" (dostępna w repo), dane zbierane za świadomą zgodą uczestników | **Główne źródło nowych klas.** Więcej danych niż wstępnie szacowałem, wystarczy na fine-tuning z mocną augmentacją, nie tylko czysty few-shot (sekcja 3). Repo: [github.com/google-research-datasets/scin](https://github.com/google-research-datasets/scin) |
| **DermNet (Kaggle, 23 klasy, ~19 500 zdjęć)** | Tak, wprost jako osobne klasy | **Źródłowy regulamin dermnetnz.org zakazuje użycia do AI/ML bez płatnej licencji** | **Pomijam** zdjęcia. Sama lista nazw kategorii (nie chroniona prawem autorskim) może posłużyć jako inspiracja do taksonomii klas. |
| **SD-198 / SD-260** | Częściowo (różne typy egzemy, nie wprost "atopic dermatitis") | Pochodzi z serwisu DermQuest (już nieistniejącego), "open access" w literaturze, ale bez jasnego tekstu licencji dla reużycia komercyjnego | Traktuję **ostrożnie**, jako dodatkowy zbiór testowy/benchmarkowy z ujawnionym pochodzeniem, nie jako główne źródło treningowe. |
| **PAD-UFES-20** (2020, Brazylia) | Nie, 6 klas zmian barwnikowych/nowotworowych (BCC, SCC, AK, SEK, MEL, NEV) | **CC-BY 4.0**, jasna, permisywna licencja | **Dodaję do obecnych 7 klas** (więcej różnorodności, dane demograficzne, typ skóry Fitzpatrick). Dostępny też przez ISIC Archive: [api.isic-archive.com/collections/406](https://api.isic-archive.com/collections/406/) |
| **ISIC Archive** (ciągle rozwijany) | Nie (zmiany barwnikowe) | Obrazy tagowane CC0/CC-BY per obraz | Kontynuuję jako trzon dla klas barwnikowych. |
| **DERM12345 / Derm1M / SkinDisNet** (2024–2025, nowe) | Częściowo/nieznane | Nowe publikacje badawcze, dostęp i licencje do zweryfikowania indywidualnie | Monitoruję, ale nie blokuję się na nich w tej iteracji. |

### Miks danych
1. **Zmiany barwnikowe (obecne 7 klas):** HAM10000 + ISIC bez zmian, plus PAD-UFES-20 jako dodatek (nowa różnorodność, CC-BY).
2. **Łuszczyca, AZS/egzema i inne stany zapalne:** SCIN jako główne źródło. Przy 171 (psoriasis) i 729 (eczema) przypadkach ma sens fine-tuning z mocną augmentacją, nie tylko czyste embeddingi z modelu fundamentalnego, choć oba podejścia i tak porównuję empirycznie (sekcja 3).
3. **Decyzja taksonomiczna:** SCIN grupuje "atopic dermatitis" pod szerszą etykietą "eczema" (zweryfikowane: dopasowanie po samej frazie "atopic dermatitis" w etykietach dermatologów dało 0 wyników, wszystko jest podpięte pod "eczema"). Kliniczne rozróżnienie AZS od innych wyprysków częściowo wymaga wywiadu, nie samego obrazu, więc zaczynam od jednej klasy `eczema_atopic_dermatitis` zamiast sztucznie rozdzielać na dwie, dopóki nie będzie więcej dobrze zetykietowanych danych.
4. **Ton skóry w danych psoriasis/eczema nie jest równomierny.** Z 830 unikalnych przypadków (obie klasy razem) >99% ma metadane Fitzpatrick/Monk, więc stratyfikacja z sekcji 4 jest wykonalna, ale rozkład jest przesunięty w stronę jaśniejszych odcieni (Monk 2-3 dominuje, Monk 8-10 to pojedyncze przypadki). To ograniczenie zostaje jawnie udokumentowane, nie da się go w pełni zniwelować przy obecnym rozmiarze zbioru.

---

## 2. Taksonomia klas

**Obowiązująca taksonomia (Stage B, detekcja + klasyfikacja):**
`melanocytic_nevus`, `melanoma`, `basal_cell_carcinoma`, `actinic_keratoses`, `benign_keratosis_like`, `dermatofibroma`, `vascular_lesion`

We frontendzie każda klasa ma przypisany poziom ryzyka, który steruje zaleceniem w raporcie (`frontend/lib/lesion-classes.ts`):
- **wysokie:** `melanoma`, `basal_cell_carcinoma` (nowotwory złośliwe)
- **podwyższone:** `actinic_keratoses` (zmiana przedrakowa, w HAM10000 obejmuje też chorobę Bowena)
- **niskie:** `melanocytic_nevus`, `benign_keratosis_like`, `dermatofibroma`, `vascular_lesion`

**Archiwum — nowe klasy planowane dla porzuconego Stage C (nie realizujemy):**
- `psoriasis` (łuszczyca)
- `eczema_atopic_dermatitis` (AZS/egzema)
- opcjonalnie w kolejnej iteracji, jeśli SCIN da wystarczająco danych: `urticaria` (pokrzywka), `tinea` (grzybica skóry), `acne`

**Nowa klasa techniczna:** `healthy_no_finding`, czyli jawna kategoria "brak istotnej zmiany", żeby model miał gdzie "odpowiedzieć negatywnie" zamiast na siłę dopasowywać zdrową skórę do jednej z chorobowych klas. Dobry pomysł z poprzedniej wersji TODO, więc go zachowuję.

---

## 3. Architektura

### Problem z rozszerzeniem obecnego pipeline'u 1:1
Obecny pipeline to Stage A (YOLOv8 detekcja), który wycina box, a potem Stage B (YOLOv8-cls klasyfikacja crop'a). Działa dobrze dla zmian barwnikowych, bo są to pojedyncze, dobrze odgraniczone zmiany, które da się ująć w ramkę.

Łuszczyca i AZS nie są tego typu zmianami. To choroby rozlane, obejmujące często wiele okolic ciała jednocześnie, o nieregularnych, nieostrych granicach. Potwierdza to sam rynek danych: żaden ze znalezionych datasetów zapalnych chorób skóry (SCIN, DermNet, SD-198) nie ma adnotacji bounding-box, wszystkie etykietują całe zdjęcie. To nie przypadek, tylko odzwierciedlenie natury tych chorób: pole badawcze samo traktuje je jako problem klasyfikacji obrazu, nie detekcji obiektu.

**Decyzja: pipeline hybrydowy** (sierpień 2026; część dotycząca Stage C porzucona 2026-09-13, obowiązuje tylko Stage A + B)
- Stage A + B bez zmian koncepcyjnych, nadal detekcja + klasyfikacja crop'a dla 7 klas barwnikowych, z PAD-UFES-20 dołożonym do treningu.
- Nowy Stage C: klasyfikacja wieloetykietowa (multi-label) całego zdjęcia, uruchamiana równolegle do Stage A, dedykowana chorobom rozlanym (`psoriasis`, `eczema_atopic_dermatitis` i przyszłe). Multi-label, nie single-label, bo kilka schorzeń zapalnych może współwystępować na jednym zdjęciu, więc pojedyncza etykieta typu "top-1" byłaby nieadekwatna.
- W `AnalysisResponse` dochodzi pole `diffuse_predictions: list[ClassificationPrediction]`, a `mode` dostaje trzecią wartość (`"diffuse"`) obok istniejących `"detection"`/`"classification"`.

### Wybór modelu: EfficientNet czy model fundamentalny dermatologiczny

**EfficientNet**
Solidny, sprawdzony wybór. Publikacje pokazują EfficientNet-B0 bijący ResNet-50 na HAM10000 (AUC makro/mikro 0,93/0,97 wobec gorszego wyniku ResNet-50), a EfficientNet-B4 osiąga ~87,9% top-1 accuracy / 87% F1 na pełnym 7-klasowym HAM10000. To realna, mierzalna poprawa względem obecnego backbone'u Ultralytics-cls.

**Modele fundamentalne Google dla dermatologii**
Google (Health AI Developer Foundations) udostępnia za darmo, z otwartymi wagami, modele trenowane specjalnie pod obrazy dermatologiczne:
- **Derm Foundation** (BiT-ResNet-101x3, trenowany kontrastywnie + fine-tuning diagnostyczny). Trening lekkiego klasyfikatora, np. regresji logistycznej, na jego embeddingach dawał w publikacjach 10–15 punktów procentowych wyższą dokładność niż standardowy transfer learning z tą samą ilością danych. Google oznacza go już jako "legacy" i poleca następcę.
- **MedSigLIP** (2025, 400M parametrów, wagi w pełni otwarte). Trenowany też na obrazach dermatologicznych (obok RTG, histopatologii, OCT itd.), osiąga AUC 0,881 przy linear-probingu na 79 schorzeniach skóry.

To ma bezpośrednie znaczenie przy tak małych zbiorach jak SCIN-subset (56 zdjęć łuszczycy): im mniej danych, tym większa przewaga gotowych embeddingów domenowych nad trenowaniem/fine-tuningiem sieci konwolucyjnej od zera czy z wag ImageNet.

**Decyzja:**
1. Dla Stage B (barwnikowe, dużo danych): EfficientNet-B0/B3 fine-tuning. Tu ma sens, danych jest sporo.
2. Dla nowego Stage C (łuszczyca/AZS, mało danych): najpierw MedSigLIP/Derm Foundation embeddings + lekki klasyfikator, a dopiero jeśli wyniki będą niezadowalające, przejście na fine-tuning EfficientNet z mocną augmentacją. Oba podejścia implementuję za flagą (`--backbone efficientnet|medsiglip`) w nowym skrypcie Colab i porównuję empirycznie na tym samym splicie. To tani eksperyment, bo zmienia się tylko "featuryzator", nie cały pipeline.
3. W obu przypadkach rezygnuję z ograniczenia, że musi to być model Ultralytics-cls. Stage B/C stają się zwykłymi modelami PyTorch (`timm` dla EfficientNet, `transformers`/HF dla MedSigLIP), eksportowanymi do ONNX/TorchScript i ładowanymi w FastAPI bez `ultralytics.YOLO(...)`. Stage A (detekcja) zostaje przy YOLOv8, bo to nadal dobry, standardowy wybór do samej detekcji.

### Baseline: YOLOv8n-cls + PAD-UFES-20 + imgsz=224 (zmierzone, 2026-08-11)

Zanim zdecydowałem się na EfficientNet, sprawdziłem najpierw tanim kosztem, ile daje sama poprawa danych/rozdzielczości bez zmiany architektury (`train_balanced_ham_isic_colab.py`, dodane PAD-UFES-20 + `imgsz` 128→224). Wcześniej nigdzie w repo nie było zapisanej realnej dokładności obecnego modelu, więc to pierwszy prawdziwy punkt odniesienia.

Wynik na zbiorze testowym (1028 próbek, `test_metrics.json`):
- **Accuracy: 71,3%, macro F1: 0,736**
- Recall per klasa: `actinic_keratoses` 0,704, `basal_cell_carcinoma` 0,785, `benign_keratosis_like` 0,635, `dermatofibroma` 0,833, `melanocytic_nevus` 0,725, **`melanoma` 0,68**, `vascular_lesion` 0,88

Najważniejsza obserwacja: **recall dla `melanoma` to tylko 0,68**, a z macierzy pomyłek wynika, że 14 z 200 czerniaków w teście model sklasyfikował jako `melanocytic_nevus`, czyli najgorszy możliwy błąd (znamię łagodne zamiast czerniaka). Kolejne 22 poszły jako `benign_keratosis_like`, 12 jako `basal_cell_carcinoma`, 12 jako `actinic_keratoses`. Razem 64/200 (32%) czerniaków źle sklasyfikowanych.

`benign_keratosis_like` ma najniższy recall (0,635), myli się głównie z `melanoma` i `actinic_keratoses`, ale to mniej groźny kierunek pomyłki klinicznie (łagodna zmiana oznaczona jako podejrzana, nie odwrotnie).

### Baseline: YOLO26n-cls, ten sam split (zmierzone, 2026-08-12)

Zanim przeszedłem do EfficientNetu, sprawdziłem jeszcze tanim kosztem (jedna flaga `--model`), czy sama zmiana na najnowszą generację YOLO (YOLO26, styczeń 2026, ma gotowe wagi ImageNet do klasyfikacji i architekturę NMS-free szybszą na CPU) coś daje, zanim przejdę do architektury spoza rodziny YOLO.

Wynik na tym samym splicie testowym (1028 próbek):
- **Accuracy: 71,7%, macro F1: 0,741** (YOLOv8n-cls: 71,3% / 0,736)
- Recall melanoma: **0,705** (YOLOv8n-cls: 0,68), ale recall `actinic_keratoses` spadł do 0,670 (z 0,704), a `dermatofibroma` do 0,75 (z 0,833)

To praktycznie remis. Przy 200 próbkach na klasę błąd standardowy dla proporcji to ~3,2 pp, więc różnice rzędu 0,4 pp accuracy czy nawet 2,5 pp recall melanoma mieszczą się w szumie statystycznym. Co więcej, mimo nominalnej poprawy recall melanoma, **liczba czerniaków błędnie sklasyfikowanych jako `melanocytic_nevus` (najgroźniejszy błąd) wzrosła z 14/200 do 21/200** — patrzenie tylko na zagregowany recall może maskować pogorszenie w najważniejszym konkretnym typie pomyłki.

**Wniosek:** nowsza generacja w rodzinie YOLO nie daje realnej poprawy. Potwierdza to hipotezę z sekcji "Wybór modelu" — problem nie jest w numerze wersji, tylko w tym, że cała rodzina YOLO-cls to architektury zoptymalizowane pod detekcję/edge, nie pod czystą klasyfikację. Nie szukam dalej w rodzinie YOLO, przechodzę do EfficientNetu.

To jest teraz liczba do pobicia przez EfficientNet, trenowany na dokładnie tym samym splicie danych (`balanced_yolo_cls`), żeby porównanie było uczciwe. Priorytet przy porównaniu: recall `melanoma` i konkretnie liczba pomyłek melanoma→nevus, nie samo accuracy.

### EfficientNet-B0 i B3, ten sam split (zmierzone, 2026-08-13) — finalny wynik na razie

Wytrenowałem EfficientNet-B0 i B3 (`timm`, `train_efficientnet_cls_colab.py`) na dokładnie tym samym splicie testowym (1028 próbek) co powyższe baseline'y YOLO.

| Metryka | YOLOv8n-cls | YOLO26n-cls | EfficientNet-B0 | **EfficientNet-B3** |
|---|---|---|---|---|
| Accuracy | 71,3% | 71,7% | 72,9% | **76,3%** |
| Macro F1 | 0,736 | 0,741 | 0,744 | **0,806** |
| Recall `melanoma` | 0,68 | 0,705 | 0,71 | **0,725** |
| Recall `dermatofibroma` | 0,833 | 0,75 | 0,792 | **0,917** |
| Recall `vascular_lesion` | 0,88 | 0,88 | 0,88 | **1,0** |
| **melanoma → melanocytic_nevus** | **14/200** | 21/200 | 20/200 | **22/200 (najgorzej)** |
| Łącznie źle sklasyfikowanych melanoma | 64/200 | 59/200 | 58/200 | **55/200 (najlepiej)** |

**EfficientNet-B3 jest wyraźnie najsilniejszym z czterech przetestowanych modeli** — lepszy praktycznie na każdej osi: accuracy, macro F1, recall niemal każdej klasy z osobna, a nawet łączna liczba błędnie sklasyfikowanych czerniaków (55/200, najmniej ze wszystkich).

**Ale utrzymuje się niepokojący wzorzec z poprzednich dwóch eksperymentów:** konkretnie pomyłka melanoma→melanocytic_nevus (najgroźniejszy możliwy błąd kliniczny) jest tu najgorsza ze wszystkich czterech modeli — 22/200. To już **czwarty eksperyment z rzędu, gdzie ten typ błędu rośnie monotonicznie wraz z siłą modelu** (14→21→20→22), mimo że każdy kolejny model jest ogólnie lepszy. Hipoteza: silniejsze modele odwzorowują dokładniej rzeczywiste podobieństwo wizualne melanoma/nevus (klinicznie też bywają trudne do odróżnienia), więc zamiast rozkładać błąd na wiele klas jak słabszy model, konsekwentnie "decydują się" akurat na nevus jako najbliższego sąsiada.

Niezweryfikowane jeszcze złagodzenie: aplikacja i tak flaguje `uncertain=true`, gdy margines między top-1 a top-2 < `DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD` (0,1). Jeśli te 22 pomyłki mają w większości niski margines, user i tak zobaczy ostrzeżenie o niepewności zamiast fałszywie pewnego wyniku "to znamię" — ale tego jeszcze nie zmierzyłem osobno.

**Decyzja:** EfficientNet-B3 jako kandydat do produkcji na Stage B, backend już to obsługuje (`DERMAVISION_CLASSIFICATION_BACKEND=efficientnet`, wspólny interfejs `ClassifierBackend` w `backend/main.py`, commit `b3ccecc`). Test na realnym VPS (2,25GB RAM, CPU-only) — czas inferencji i zużycie pamięci — to następny krok przed ostateczną decyzją o zamianie `best_ham.pt` w produkcji.

### EfficientNet-B5 + naprawione balansowanie klas (zmierzone, 2026-08-19) — wycofane z produkcji

Dwie zmiany naraz w `train_efficientnet_cls_colab.py`: `--backbone efficientnet_b5`, i naprawa balansowania klas (wcześniej `--target-train-per-class=1200` obcinał klasy większościowe i dopychał mniejszościowe fizycznymi duplikatami zdjęć; teraz limit tylko przycina klasy nadreprezentowane, a niedobór klas mniejszościowych kompensuje `CrossEntropyLoss(weight=...)` liczony z realnych liczności, bez duplikacji).

Wynik na tym samym splicie testowym (1028 próbek, `test_metrics_efficientnet_b5.json`):
- **Accuracy: 81,5%** (B3: 76,3%), macro F1 0,841 (B3: 0,806)
- **Recall `melanoma`: 0,84** (B3: 0,725) — spory skok
- `melanoma → melanocytic_nevus`: **20/200** (B3: 22/200) — pierwszy spadek w tej serii pomiarów po trzech eksperymentach z rzędu, gdzie rosło (14→21→20→22→**20**)
- `benign_keratosis_like` (najsłabsza klasa w B3, recall 0,63) poprawiła się do 0,79 recall

**Ale w drugą stronę: `melanocytic_nevus → melanoma` wzrosła z 25/200 (B3) do 34/200 (B5).** To 65% wszystkich fałszywych predykcji "melanoma" w tym runie to w rzeczywistości zwykłe znamiona — precyzja `melanoma` spadła do 76,4%. Potwierdzone praktycznym testem: typowe zdjęcie znamienia melanocytarnego dostało 56% pewności na "melanoma".

Przy tej okazji znaleziony osobny, niezależny bug w froncie: backend poprawnie liczy `uncertain=true` (56% < próg 65%) z powodem `low_classification_confidence`, ale `frontend/app/page.tsx:517` (`hasResults && uncertain && !isUrgent`) **ukrywa banner "Wynik z niską pewnością" właśnie wtedy, gdy etykieta jest "pilna"** (`melanoma`/`basal_cell_carcinoma` w `URGENT_LABELS`) — użytkownik widzi tylko pewnie wyglądający czerwony banner "Wymagana konsultacja dermatologa" bez kontekstu, że model wcale nie jest tego pewny. Dotyczy każdego backendu klasyfikacji, nie tylko B5.

**Decyzja: zostajemy na EfficientNet-B3 w produkcji** — mimo gorszych zagregowanych metryk, w praktycznych testach zachowuje się lepiej (mniej fałszywych alarmów na zwykłych znamionach).

**Diagnoza przyczyny (zmierzone z logów treningu B5):** sprawdzone, czy to asymetria wag klas między `melanoma` i `melanocytic_nevus` — **nie jest.** Log treningu (`Class weights: {...}`) pokazuje, że obie klasy dostały **identyczną wagę 0,633** (obie przekroczyły cap `--target-train-per-class=3000` — 13119 i 4574 surowych zdjęć — więc `CrossEntropyLoss(weight=...)` nie faworyzuje żadnej z nich względem drugiej). To wyklucza najprostszą hipotezę i wskazuje na dwie inne, bardziej prawdopodobne przyczyny:
1. **Ekstremalny rozstrzał wag innych klas** — `dermatofibroma` (9,939) i `vascular_lesion` (9,352) mają wagi ~15x wyższe niż melanoma/nevus/bcc (0,633). Tak duży rozstrzał mógł zdominować wczesne gradienty i pośrednio przesunąć całą wspólną przestrzeń cech (w tym granicę melanoma/nevus), mimo że same te dwie klasy mają wagę równą.
2. **Zwykły recall/precyzja tradeoff** — melanoma i nevus dostały w B5 2,5x więcej realnych zdjęć treningowych niż w starym B3 (cap 1200→3000, obie klasy zawsze w pełni nasycały limit w obu wariantach) plus większy backbone. To mogło samo z siebie przesunąć operating point modelu w stronę wyższej czułości na melanoma kosztem precyzji, niezależnie od mechanizmu ważenia klas.

Do zrobienia później, w kolejności od najtańszego:
- [x] **Temperature scaling / kalibracja progu** na już wytrenowanym B5 — zmierzone 2026-08-20, zerowy efekt, patrz sekcja poniżej
- [x] **Ensemble B3 + B5** — zmierzone 2026-08-20, wygrywa z obydwoma modelami osobno, patrz sekcja poniżej
- [x] **Przycięty/łagodniejszy rozstrzał wag klas** — zmierzone 2026-08-23, **pogorszyło dokładnie ten problem, który miało naprawić** (nie wdrożone), patrz sekcja poniżej
- [x] Naprawić `frontend/app/page.tsx:517` — zrobione 2026-08-20, usunięty warunek `!isUrgent`, banner niskiej pewności pokazuje się teraz razem z bannerem "pilne"
- [x] **Wyższa rozdzielczość (imgsz 224→320) + focal loss**, pojedynczy B5 — zmierzone 2026-08-23, **też nie pomogło** (`test_metrics_efficientnet_b5_v3.json`), patrz sekcja poniżej
- [x] **Destylacja z ensemble** (B3+B5 → pojedynczy student) — zmierzone 2026-08-23, **częściowy sukces, nie zastępuje ensemble**, patrz sekcja poniżej
- [x] **Inny backbone** (ConvNeXt-Tiny zamiast EfficientNet-B5) — zmierzone 2026-08-24, **najlepszy pojedynczy model dotąd, ale asymetryczny profil błędów**, patrz sekcja poniżej
- [ ] Po ewentualnym wdrożeniu ensemble, ponownie rozważyć samodzielne B5 do produkcji (albo porzucić na rzecz ensemble, jeśli ten sprawdzi się w praktyce)

### Temperature scaling + ensemble B3+B5 (zmierzone, 2026-08-20)

Zmierzone skryptem `backend/colab/calibrate_ensemble_efficientnet_colab.py` (nowy, samodzielny, nie trenuje niczego — tylko liczy logity na już wytrenowanych checkpointach B3/B5 na tym samym splicie testowym).

**Temperature scaling — zerowy efekt.** Dopasowany `T = 1,002` na splicie walidacyjnym (LBFGS, minimalizacja NLL) — praktycznie brak zmiany (val NLL 0,9182→0,9185). Model już był blisko skalibrowany zagregowanie. Ważniejsze odkrycie przy okazji: **28 z 34** fałszywych alarmów `melanocytic_nevus→melanoma` w teście B5 **już dziś ma pewność poniżej progu 0,65**, więc backend i tak je flaguje jako `uncertain` — i to się nie zmienia po kalibracji. Realne ryzyko to więc nie "34 fałszywe alarmy", tylko **6 przypadków, gdzie model jest pewnie zły** — a tych nie da się naprawić samą kalibracją (to nie problem przesunięcia pewności, tylko złego rankingu). Wynik zapisany w `temperature_efficientnet_b5.json`.

**Ensemble B3+B5 — wygrywa.** Uśrednianie softmax przy wadze B5=0,3 (`ensemble_w0.3`) bije oba modele osobno na wszystkich trzech osiach jednocześnie:

| Wariant | Accuracy | Recall `melanoma` | mel→nev (przeoczony rak) | nev→mel (fałszywy alarm) |
|---|---|---|---|---|
| B3 only | 78,1% | 82,5% | 19 | 30 |
| B5 only | 81,5% | 84,0% | 20 | 34 |
| **ensemble (B5=0,3)** | 81,1% | **85,0%** | **16** | **25** |
| ensemble (B5=0,5) | **83,7%** | 86,5% | **15** | 27 |
| ensemble (B5=0,7) | 82,4% | 84,0% | 22 | 32 |

`w=0,3` ma najmniej fałszywych alarmów (priorytet, bo to dokładnie ten problem, który wywalił B5 z produkcji), `w=0,5` ma lepszą ogólną accuracy/recall i mniej przeoczonych czerniaków kosztem odrobinę więcej fałszywych alarmów — obie sensowne, `w=0,3` bezpieczniejsza. Pełne wyniki w `test_metrics_ensemble_*.json` / `ensemble_summary.json`.

**Ważne zastrzeżenie odkryte przy okazji:** przeliczone tu "B3 only" (30 fałszywych alarmów) **nie zgadza się** z wcześniej zapisanym wynikiem (`test_metrics_efficientnet_b3.json`, 25 fałszywych alarmów). B5 zgadza się idealnie z wcześniejszym pomiarem, więc split jest ten sam — różni się sam checkpoint B3 na Drive (prawdopodobnie nadpisany późniejszym uruchomieniem skryptu treningowego, którego domyślny `--backbone` to wciąż `efficientnet_b3`). Lokalna kopia w repo (`backend/best_efficientnet_b3.pt`, sha256 `b8f6469d09af62355d09ad0f8010d39011bff4b0890ab1aa78a169786da0a30a`, z 2026-08-13) to prawdopodobnie ten sam plik co na VPS-ie — **do zweryfikowania przez porównanie hasha na serwerze**, zanim zaufamy wagom `0,7/0,3` bezkrytycznie. Jeśli hash się nie zgadza, ensemble trzeba przeliczyć jeszcze raz z właściwym B3.

**Zaimplementowane w kodzie (2026-08-20):** `EnsembleClassifierBackend` w `backend/main.py`, aktywowany przez `DERMAVISION_CLASSIFICATION_BACKEND=ensemble`, ścieżki i wagi konfigurowalne przez `DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS`/`DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS` (domyślnie B3=0,7/B5=0,3). **Wdrożone na VPS (2026-08-23)** — działa w produkcji, poniższe kroki nie zostały jednak jawnie potwierdzone/udokumentowane po fakcie, dopisać jeśli pojawi się potrzeba retroaktywnej weryfikacji:
- [ ] Zweryfikować hash `best_efficientnet_b3.pt` na VPS vs. lokalny/Drive (patrz wyżej) — deployment działa, więc plik na pewno tam jest, ale nie potwierdzono, czy to dokładnie ten checkpoint co w pomiarach ensemble/destylacji powyżej
- [x] Wgrać `best_efficientnet_b5.pt` na VPS (obok już tam stojącego B3) — musiało się wydarzyć, żeby wdrożenie zadziałało
- [x] Ustawić 3 zmienne środowiskowe w `backend/.env` na VPS, `git pull` + `docker compose up -d --build` — musiało się wydarzyć, żeby wdrożenie zadziałało
- [ ] Sprawdzić realne zużycie RAM z dwoma modelami naraz wczytanymi (limit 2,25 GB) — działa, więc się zmieściło, ale dokładna liczba niezmierzona

### Złagodzone wagi klas, B5 samodzielnie (zmierzone, 2026-08-23) — odrzucone

Przetrenowany B5 od zera na tym samym splicie (1028 próbek testowych), jedyna zmiana względem oryginalnego treningu B5 z sekcji wyżej: `compute_class_weights()` z `--class-weight-power 0,5` (pierwiastek zamiast surowej odwrotności częstości — rozstrzał wag df/vasc vs melanoma/nevus spada z ~15,7x do ~4x). Wynik w `test_metrics_efficientnet_b5_v2.json`.

| Metryka | B5 oryginalny | **B5 + złagodzone wagi** | ensemble (B5=0,3), dla porównania |
|---|---|---|---|
| Accuracy | 81,5% | **82,4%** | 81,1% |
| Recall `melanoma` | 0,84 | **0,85** | 0,85 |
| `melanoma → melanocytic_nevus` (przeoczony rak) | 20 | **23 (gorzej)** | **16** |
| `melanocytic_nevus → melanoma` (fałszywy alarm) | 34 | **38 (gorzej)** | **25** |

**Hipoteza z sekcji wyżej odrzucona.** Złagodzenie rozstrzału wag klas rzeczywiście podniosło ogólną accuracy i recall melanoma (mniej "przesady" wagowej pomogło klasom jak `actinic_keratoses`), ale **konkretnie para melanoma/nevus pogorszyła się w obu kierunkach jednocześnie**, mimo że to właśnie tę parę miało naprawić. Możliwe wyjaśnienie (niezweryfikowane): zmniejszenie wag rzadkich klas (df/vasc) proporcjonalnie zwiększa udział gradientu przypadający na melanoma/nevus podczas treningu, co mogło pogłębić ich wzajemne "entanglement" zamiast je rozdzielić.

**Decyzja: nie wdrażać `best_efficientnet_b5_v2.pt`.** Ensemble (B5=0,3) nadal jest jedyną zmierzoną opcją, która bije bazowy B5 na obu kierunkach pomyłki melanoma/nevus jednocześnie — zostaje priorytetem do wdrożenia na VPS (checklist w sekcji "Temperature scaling + ensemble" wyżej). Kolejna próba w kierunku pojedynczego modelu: wyższa rozdzielczość + focal loss (patrz checklist wyżej), potem ewentualnie inny backbone — każde jako osobny, izolowany eksperyment.

### Wyższa rozdzielczość + focal loss, B5 samodzielnie (zmierzone, 2026-08-23) — też odrzucone

Drugi z rzędu eksperyment na samym B5: `--imgsz 224→320` (dane i tak już zapisane do 320px, więc trening przy 224 tracił dostępny detal) + focal loss zamiast zwykłego ważonego CrossEntropy (miało skupić gradient na trudnych przykładach granicznych melanoma/nevus, niezależnie od częstości klas). Wynik w `test_metrics_efficientnet_b5_v3.json`.

| Metryka | B5 oryginalny | B5 + softened weights (v2) | **B5 + res320+focal (v3)** | ensemble (B5=0,3), dla porównania |
|---|---|---|---|---|
| Accuracy | 81,5% | 82,4% | **80,9% (gorzej niż baseline)** | 81,1% |
| Recall `melanoma` | 0,84 | 0,85 | **0,82 (gorzej niż baseline)** | 0,85 |
| `melanoma → melanocytic_nevus` | 20 | 23 | **23 (gorzej)** | **16** |
| `melanocytic_nevus → melanoma` | 34 | 38 | **33 (w granicach szumu, ~bez zmian)** | **25** |

**Też nie zadziałało — tym razem pogorszyło się nawet accuracy i recall melanoma, nie tylko para melanoma/nevus.** Podczas treningu widać było narastający rozjazd train/val (train_acc doszło do 98,5% do epoki 23, przy val_acc oscylującym 72–80%) — prawdopodobnie mniejszy batch (12 zamiast 24, wymuszony przez wyższą rozdzielczość) w połączeniu z większym obrazem dał więcej przeuczenia, które zjadło potencjalny zysk z lepszej widoczności detali.

**To już drugi z rzędu eksperyment na samym B5, który nie dogania ensemble na obu kierunkach pomyłki jednocześnie.** Decyzja: nie wdrażać `best_efficientnet_b5_v3.pt`. Zamiast kolejnych heurystyk treningowych, następny krok to **destylacja z ensemble** (patrz checklist wyżej) — bezpośrednio celuje w to, co faktycznie działa w ensemble, zamiast zgadywać.

### Destylacja z ensemble, B5 jako student (zmierzone, 2026-08-23) — częściowy sukces, nie zastępuje ensemble

Skrypt `backend/colab/distill_ensemble_efficientnet_colab.py`: student B5 (`imgsz=224`, bez stackowania z rozdzielczością/focal z eksperymentu v3) trenowany na `0,7 × KL(ensemble_probs ‖ student_probs) + 0,3 × CrossEntropy(student, prawdziwa_etykieta)`, nauczyciel = zamrożony ensemble B3+B5 (wagi 0,7/0,3, jak w produkcji). Wynik w `test_metrics_efficientnet_b5_distilled.json`.

| Metryka | B5 oryginalny | B5 v2 (softened weights) | B5 v3 (res320+focal) | **B5 distilled** | ensemble (B5=0,3) |
|---|---|---|---|---|---|
| Accuracy | 81,5% | 82,4% | 80,9% | 81,9% | 81,1% |
| Recall `melanoma` | 0,84 | 0,85 | 0,82 | 0,845 | 0,85 |
| `melanoma → melanocytic_nevus` (przeoczony rak) | 20 | 23 | 23 | **18 (najlepszy wynik solo)** | 16 |
| `melanocytic_nevus → melanoma` (fałszywy alarm) | 34 | 38 | 33 | **38 (bez poprawy)** | 25 |

**Pierwszy eksperyment na samym B5, który realnie poprawił `melanoma → melanocytic_nevus`** (20→18, klinicznie ważniejszy kierunek: przeoczony czerniak) — jedyny z czterech solo-B5 wariantów lepszy od oryginału na tej osi. Ale `melanocytic_nevus → melanoma` (fałszywy alarm) w ogóle się nie ruszył — 38/200, tak samo źle jak w najgorszym dotychczasowym wariancie (v2).

**Wniosek po czterech próbach na samym B5 (softened weights, res+focal, destylacja + wcześniejszy baseline):** żadna nie dogoniła ensemble na obu kierunkach pomyłki jednocześnie — `nevus→melanoma` wygląda na uporczywą cechę pojedynczego B5 przy tym zbiorze danych, nie coś, co dają się odkręcić samymi sztuczkami treningowymi. Destylacja jest najbliżej (poprawia jedną z dwóch osi wyraźnie), ale nie zastępuje w pełni ensemble.

**Decyzja (2026-08-23): ensemble (B3+B5, w=0,3) zostaje w produkcji — wdrożone.** Zob. checklist wdrożenia niżej (część kroków potwierdzona przez działające wdrożenie, ale hash B3/RAM na VPS nie zostały jawnie zweryfikowane — do doprecyzowania, jeśli pojawi się potrzeba). **Zrewidowane 2026-08-24, patrz eksperyment z ConvNeXt-Tiny poniżej.**

### Inny backbone: ConvNeXt-Tiny samodzielnie (zmierzone, 2026-08-24) — najlepszy pojedynczy model dotąd

Skrypt `backend/colab/train_altbackbone_cls_colab.py`: ConvNeXt-Tiny (~28,6M parametrów, podobny rozmiar do B5) zamiast EfficientNet, ten sam przepis co oryginalny baseline B5 poza architekturą (`imgsz=224`, surowe wagi klas `power=1,0`, zwykły CrossEntropy) — jedyna zmienna to backbone. Wymagało dodania LR warmupu (`--warmup-epochs`, domyślnie 2) i obniżenia `--lr` z 3e-4 do 1e-4 — bez tego pierwsza epoka miała accuracy poniżej losowego zgadywania (LayerNorm w ConvNeXt jest dużo wrażliwszy na duży pierwszy krok optymalizatora niż BatchNorm w EfficientNet). Wynik w `test_metrics_convnext_tiny.json`.

| Metryka | B5 oryginalny | B5 distilled (najlepszy solo EfficientNet) | **ConvNeXt-Tiny** | ensemble (B5=0,3) |
|---|---|---|---|---|
| Accuracy | 81,5% | 81,9% | **84,2% (najlepszy)** | 81,1% |
| Recall `melanoma` | 0,84 | 0,845 | **0,895 (najlepszy)** | 0,85 |
| `melanoma → melanocytic_nevus` (przeoczony rak) | 20 | 18 | **10 (najlepszy, prawie 2x lepiej niż baseline)** | 16 |
| `melanocytic_nevus → melanoma` (fałszywy alarm) | 34 | 38 | 35 (bez poprawy, w okolicy najgorszych wyników) | **25 (najlepszy)** |

**Pierwszy pojedynczy model, który realnie pobił ensemble na trzech z czterech osi jednocześnie** (accuracy, recall melanoma, przeoczone raki) — i to wyraźnie, nie w granicach szumu. `melanoma → melanocytic_nevus` spadło do 10/200, najniżej ze wszystkich siedmiu dotąd zmierzonych wariantów (baseline, v2, v3, distilled, ensemble w0.3/0.5/0.7).

**Ale `nevus → melanoma` nadal nie ruszone** — 35/200, w tej samej złej okolicy co najgorsze próby na EfficientNet. Interpretacja: ConvNeXt przesunął punkt pracy modelu wyraźnie w stronę czułości ("w razie wątpliwości, zgłoś czerniaka") — kosztem więcej fałszywych alarmów na zwykłych znamionach, ale z radykalnie mniej przeoczonymi prawdziwymi czerniakami. Klinicznie to prawdopodobnie korzystniejszy kierunek asymetrii niż odwrotny (fałszywy alarm = niepotrzebna wizyta u dermatologa; przeoczony rak = brak leczenia), więc mimo że to nie jest pełne rozwiązanie problemu z obu stron naraz, może być lepszym kompromisem niż ensemble w praktyce.

**Rozmiar:** ~110-115 MB (state_dict fp32), porównywalny z B5 — podmiana na pojedynczy ConvNeXt nie zwiększa zużycia RAM/miejsca względem obecnego ensemble, a **upraszcza produkcję do jednego modelu** (adresuje architektoniczne zastrzeżenie z 2026-08-23 o trzymaniu dwóch modeli naraz).

**Decyzja (2026-08-24): wdrożenie `best_convnext_tiny.pt` na VPS w toku**, jako potencjalny zamiennik dla ensemble B3+B5 — `EfficientNetClassifierBackend` w `backend/main.py` jest już w pełni generyczny (`backbone`/`imgsz` wczytywane z checkpointu przez `timm.create_model`), więc nie wymaga zmian w kodzie, tylko: wgranie pliku wag na VPS + `DERMAVISION_CLASSIFICATION_BACKEND=efficientnet` + `DERMAVISION_CLASSIFICATION_MODEL_PATH=best_convnext_tiny.pt` w `backend/.env`. Do zrobienia po wdrożeniu:
- [ ] Porównać w praktyce z ensemble na realnych zdjęciach (nie tylko test split) — zwłaszcza subiektywne wrażenie liczby fałszywych alarmów na zwykłych znamionach
- [ ] Sprawdzić, ile z 35 `nevus→melanoma` fałszywych alarmów już łapie próg pewności 0,65 (analogicznie do analizy temperature scaling dla B5) — może realne ryzyko jest mniejsze niż surowa liczba sugeruje
- [ ] Zdecydować: ConvNeXt-Tiny zamiast ensemble (prostsza produkcja, jeden model) czy zostawić ensemble (mniej fałszywych alarmów) — do ustalenia po powyższych punktach

### Dwuetapowy (freeze→unfreeze) fine-tuning ConvNeXt (zmierzone, 2026-08-24) — odrzucone, hipoteza się nie potwierdziła

**Zaobserwowane 2026-08-24 (użytkownik, testy poza test-splitem):** `nevus→melanoma` sprawia w praktyce wrażenie częstsze, niż liczba 35/200 z testu sugeruje — traktowane jako realny, nieodłożony problem, nie tylko artefakt jednego pomiaru.

**Hipoteza (literatura):** praca 2026 na ResNet50 (wysokoczuła detekcja czerniaka) notuje zysk czułości >4pp z dwuetapowego fine-tuningu (Faza 1: backbone zamrożony, trenuje się tylko głowica; Faza 2: cały model odmrożony, fine-tuning przy niskim LR) względem jednofazowego, na analogicznym zadaniu. Zaimplementowane jako `--freeze-epochs`/`--freeze-lr` w `train_altbackbone_cls_colab.py` (domyślnie 5 epok fazy 1 przy lr=1e-3, potem faza 2 identyczna jak dotychczasowy jednofazowy przepis — imgsz=224, surowe wagi klas, warmup+lr=1e-4).

Wynik w `best_convnext_tiny_freeze.json`:

| Metryka | ConvNeXt jednofazowy (baseline, 2026-08-24) | **ConvNeXt dwuetapowy (freeze→unfreeze)** |
|---|---|---|
| Accuracy | 84,2% | **83,7% (gorzej)** |
| Recall `melanoma` | 0,895 | **0,87 (gorzej)** |
| `melanoma → melanocytic_nevus` (przeoczony rak) | 10 (najlepszy dotychczasowy wynik) | **14 (gorzej — zgubiliśmy dotychczasową przewagę)** |
| `melanocytic_nevus → melanoma` (fałszywy alarm) | 35 | **37 (lekko gorzej, w zasadzie bez zmiany)** |

**Hipoteza z literatury się nie potwierdziła na naszych danych.** Dwuetapowy protokół nie tylko nie poprawił `nevus→melanoma` (dokładnie tego, co miał naprawić — 35→37, w granicach szumu, ale na pewno nie lepiej), ale też pogorszył wszystko inne, łącznie z `melanoma→nevus`, gdzie jednofazowy ConvNeXt miał dotąd najlepszy wynik ze wszystkich eksperymentów (10/200 → 14/200).

Możliwe wyjaśnienie (niezweryfikowane): głowica trenowana samodzielnie w fazie 1 (lr=1e-3, backbone zamrożony) mogła osiąść w gorszym lokalnym optimum niż głowica trenowana od razu razem z całą siecią pod warmupem — literatura była na ResNet50 (BatchNorm, inna architektura, inny dataset), nie na ConvNeXt z tym konkretnym splitem.

**Decyzja: nie wdrażać `best_convnext_tiny_freeze.pt`.** Zostaje `best_convnext_tiny.pt` (jednofazowy, sekcja wyżej) jako najlepszy pojedynczy model dotąd. To już siódmy z rzędu eksperyment (złagodzone wagi, res+focal, destylacja, inny backbone, teraz dwuetapowy trening), gdzie `nevus→melanoma` konkretnie nie chce ustąpić samym trikom treningowym na tym samym zbiorze danych — coraz mocniejszy sygnał, że to nie jest coś, co odkręci kolejna wariacja receptury treningowej.

**Rekomendacja #2 (jedyna nieprzetestowana jeszcze, większy zakres):** segmentacja zmiany przed klasyfikacją (usunięcie zdrowej skóry/włosów/artefaktów z kadru zamiast całego bounding-boxa) — literatura wskazuje to jako dominującą metodologię redukcji fałszywych alarmów w tym zadaniu, bo nieregularność brzegu (kluczowa cecha odróżniająca czerniaka od znamienia) jest trudna do oceny, gdy w kadrze miesza się zmiana ze zdrową skórą. Dane wejściowe teoretycznie już mamy — Stage A był trenowany na ISIC 2018 Task 1, który ma maski segmentacyjne, tylko skonwertowane do bounding-boxów pod YOLO detekcję. Wymaga jednak przebudowy pipeline'u (YOLO-seg albo osobny model segmentacji + zmiana logiki przycinania w `backend/main.py`) — osobna sesja, nie jednorazowa zmiana skryptu.

Źródła: [Two-Stage Fine-Tuning of ResNet50 for High-Sensitivity Melanoma Detection](https://arxiv.org/pdf/2606.17504), [Two-Stage Deep Neural Network via Ensemble Learning for Melanoma Classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC8804371/), [A Collaborative Learning Model for Skin Lesion Segmentation and Classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC10001355/), [Melanoma and Nevus Classification Using Handcraft and Deep Learning Feature Fusion](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7516968/)

### Cross-architektoniczny ensemble: EfficientNet-B3 + ConvNeXt-Tiny (zmierzone, 2026-08-24) — nowy najlepszy wynik

Po odrzuceniu dwuetapowego fine-tuningu (wyżej) i segmentacji (za duży zakres na teraz) użytkownik zwrócił uwagę, że we własnym prywatnym teście ensemble B3+B5 sprawdzał się najlepiej praktycznie — warto więc sprawdzić ensemble złożony z **różnych rodzin architektur** (B3=EfficientNet, ConvNeXt-Tiny), nie tylko różnych rozmiarów tej samej rodziny jak dotychczasowy B3+B5. Zmierzone nowym, samodzielnym skryptem `backend/colab/ensemble_crossarch_colab.py` (uogólniona wersja `calibrate_ensemble_efficientnet_colab.py`, działa dla dowolnej pary checkpointów `timm`, nie tylko B3/B5) — tylko pomiar, bez treningu, na tym samym splicie testowym.

| Wariant | Accuracy | Recall `melanoma` | `melanoma→nevus` (przeoczony rak) | `nevus→melanoma` (fałszywy alarm) |
|---|---|---|---|---|
| B3 samodzielnie | 78,1% | 82,5% | 19 | 30 |
| ConvNeXt-Tiny samodzielnie | 84,2% | 89,5% | 10 | 35 |
| ensemble w(ConvNeXt)=0,3 | 80,6% | 86,0% | 16 | 30 |
| **ensemble w(ConvNeXt)=0,5** | **84,2%** | **88,0%** | **14** | **27** |
| ensemble w(ConvNeXt)=0,7 | 84,6% | 89,0% | 12 | 35 (zero synergii) |
| B3+B5 (w=0,3), wdrożony w produkcji | 81,1% | 85,0% | 16 | 25 |
| B3+B5 (w=0,5) | 83,7% | 86,5% | 15 | 27 |

**w=0,5 (B3 i ConvNeXt po równo) to nowy najlepszy zmierzony wynik ensemble w całym projekcie:** ta sama accuracy co sam ConvNeXt (84,2%, zero kosztu za dodanie B3), recall melanoma blisko ConvNeXt (0,88 vs 0,895), `mel→nev` wyraźnie lepszy niż B3 (14 vs 19), a `nev→mel` spada z problematycznych 35 (ConvNeXt solo, najgorszy dotychczasowy pojedynczy wynik) do 27 — w okolicy najlepszego dotąd zmierzonego wyniku (25, obecnie wdrożony B3+B5 w0,3), przy jednocześnie wyraźnie lepszej accuracy i recall melanoma niż ten wdrożony wariant. Bije wdrożony B3+B5 (w=0,3) na 3 z 4 osi (accuracy, recall, mel→nev), przegrywa tylko nieznacznie na `nev→mel` (27 vs 25, różnica 2/200).

**Ciekawy, nieoczekiwany wzorzec:** synergia na `nev→mel` jest punktowa, nie monotoniczna względem wagi — przy w=0,7 (przewaga ConvNeXt) `nev→mel` wraca dokładnie do 35, identycznie jak ConvNeXt samodzielnie, czyli zero efektu uśredniania przy tej wadze. Synergia koncentruje się konkretnie wokół zbalansowanej wagi 0,5, nie rośnie/maleje płynnie wraz z wagą.

**Decyzja: zamiana produkcyjnego ensemble — wdrożone (2026-08-25).** `best_efficientnet_b3.pt` + `best_convnext_tiny.pt` z wagą 0,5/0,5 zastąpiły B3+B5 (0,7/0,3) na VPS. Rozmiar porównywalny (ConvNeXt-Tiny ~110-115MB, podobnie do B5), więc zużycie RAM nie powinno się istotnie zmienić względem poprzedniego działającego wdrożenia. `EnsembleClassifierBackend` obsłużył to bez żadnych zmian w kodzie — tylko wgranie pliku wag i zmiana `DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS`/`_WEIGHTS` w `backend/.env`.

- [x] Wgrać `best_convnext_tiny.pt` na VPS obok istniejącego B3, zaktualizować `.env`, `docker compose up -d --build` — zrobione
- [x] Zweryfikować w praktyce (nie tylko na test-splicie) — użytkownik przetestował realnym zdjęciem znamienia melanocytarnego: model dał `melanoma` jako top-1 (spodziewane, mieści się w zmierzonych 27/200 `nev→mel`), **ale poprawnie pokazał baner "niska pewność"** (próg pewności/marginesu złapał ten przypadek) — mechanizm bezpieczeństwa zadziałał zgodnie z projektem, użytkownik nie zobaczył fałszywie pewnego wyniku
- [ ] Dalsza obserwacja w praktyce na większej liczbie zdjęć, żeby potwierdzić, że to nie odosobniony dobry przypadek

### Stage A nie wykrywa `vascular_lesion` (próba naprawy wycofana, temat wstrzymany)

**Zaobserwowane (użytkownik, 2026-08-25):** dla zdjęć zmian naczyniowych Stage A (detektor) często **w ogóle nie rysuje ramki** — zdjęcie nigdy nie trafia do klasyfikatora, niezależnie od tego, jaki mamy ensemble w Stage B. To osobny problem od wszystkiego, czym zajmowaliśmy się dotąd w tej sesji (Stage B/klasyfikacja) — dotyczy wcześniejszego etapu pipeline'u.

**Zdiagnozowana przyczyna (sprawdzone w kodzie):** `train_stage_a_detect_colab.py` trenuje detektor wyłącznie na ISIC 2018 Task 1 (maski segmentacyjne → boxy), gdzie zmiany naczyniowe są rzadkie/nieobecne — ISIC Archive historycznie zdominowany przez zmiany barwnikowe. Detektor prawdopodobnie nigdy nie widział wystarczająco przykładów tego wzorca wizualnego (rozlana czerwień, brak wyraźnej pigmentowanej granicy), więc nie rozpoznaje go jako "zmiana do zaznaczenia" (albo daje pewność poniżej `DERMAVISION_DETECTION_THRESHOLD=0,45`). Przy okazji znaleziony martwy kod: skrypt **pobiera** PH2 (`ensure_raw_datasets()`), ale nigdy go nie używa do budowy datasetu (`bootstrap_dataset()` wywołuje tylko `build_from_isic()`, nie ma `build_from_ph2()`) — nieistotne dla tego konkretnego problemu (PH2 to same zmiany melanocytarne, brak naczyniowych), ale warto odnotować jako osobną, mniejszą sprawę do ewentualnego posprzątania.

**Plan naprawy — zaimplementowane, jeszcze NIE uruchomione na Colabie:** nowy plik `backend/colab/train_stage_a_detect_vasc_colab.py` (osobny od `train_stage_a_detect_colab.py`, zgodnie z zasadą "nowy plik na nowy eksperyment" — patrz [[feedback-ml-experimentation-workflow]]). Dorzuca do treningu Stage A zdjęcia `vascular_lesion` z HAM10000 (`dx=="vasc"`) i ISIC 2019 (kolumna `VASC` jako top-score, logika parsowania metadanych skopiowana z `train_efficientnet_cls_colab.py`), z przybliżonym, heurystycznym boxem (wyśrodkowany, `WEAK_BOX_FRAC=0.85` ramki) zamiast prawdziwej maski segmentacyjnej — uzasadnione tym, że zdjęcia dermoskopowe są z założenia wykadrowane na środek zmiany. Świadomie tylko do splitu **train** (`add_vascular_lesions()` nigdy nie dotyka val/test), żeby nie zanieczyszczać metryki walidacyjnej przybliżonymi/niepewnymi etykietami. Pliki prefiksowane `vasc_<source>_...` żeby uniknąć kolizji nazw z ISIC 2018. Reszta pipeline'u (ISIC 2018 Task 1 + healthy negatives, hiperparametry) bez zmian względem oryginalnego skryptu. Bazowy checkpoint zmieniony z YOLOv8n na **YOLO26n** — świadoma decyzja użytkownika, miesza dwie zmienne naraz (nowe dane + nowsza architektura), więc porównanie z produkcją nie odizoluje, co konkretnie odpowiada za ewentualną poprawę.

**Status 2026-08-29:** trening na Colabie ukończony (80/80 epok). Val (ISIC 2018, zero zdjęć naczyniowych — nic nie mówi o skuteczności na `vascular_lesion`): precision 0,928, recall 0,938, mAP50 0,964 — brak regresji na zwykłych zmianach. Skrypt wywrócił się z braku RAM na Colabie podczas końcowej wizualizacji predykcji na test-splicie (obrazek 229/260), ale to nastąpiło **po** eksporcie wag — `best_vasc.pt` zapisany poprawnie. Plik ściągnięty, leży w `C:\Users\kubak\Desktop\DermaVision\best_vasc.pt` (5,39 MB, katalog główny repo — celowo NIE w `backend/`, nie nadpisuje produkcyjnego `backend/best.pt`, 6,25 MB).

**Wdrożenie na VPS testowym i rollback (2026-08-29):** `best_vasc.pt` wgrany na VPS (`julia130.mikrus.xyz`, `~/DermaFoto/backend/`), `DERMAVISION_DETECTION_MODEL_PATH` przełączony, `docker compose up -d --build backend`. Użytkownik zaobserwował w praktyce, że model zaczął "przekręcać" wyniki dla innych (niekoniecznie naczyniowych) zmian — podejrzenie: sztywny, wyśrodkowany box (`WEAK_BOX_FRAC=0,85`), identyczny dla każdego dodanego zdjęcia `vascular_lesion`, mógł nauczyć detektor ogólnego uprzedzenia w stronę dużych/wyśrodkowanych ramek, co pogarsza jakość crop'a trafiającego do Stage B nawet dla zmian niezwiązanych z naczyniowymi — czego mAP50 na val (ISIC 2018) by nie złapał, bo toleruje niedokładność ramki przy IoU≥0,5. Hipoteza NIE zweryfikowana empirycznie (brak dalszej diagnostyki), tylko zaproponowana. **Rollback wykonany** — VPS z powrotem na produkcyjnym `best.pt`, użytkownik potwierdził że znowu działa poprawnie.

**Wniosek na przyszłość:** podejście "jeden sztywny heurystyczny box dla wszystkich dodanych zdjęć" — odrzucone w tej formie. Jeśli temat `vascular_lesion` wróci, warto rozważyć coś mniej sztywnego niż stały `WEAK_BOX_FRAC` (np. losowy rozstrzał rozmiaru/pozycji boxa w rozsądnym zakresie zamiast identycznego kształtu za każdym razem) oraz koniecznie zmierzyć wpływ na inne klasy zmian przed wdrożeniem, nie tylko na `vascular_lesion`. Plik `backend/colab/train_stage_a_detect_vasc_colab.py` zostaje w repo jako punkt wyjścia, ale wymaga poprawki przed ponownym użyciem.

**Po tym wracamy do Stage B** — otwarte, nieprzetestowane pomysły czekają: ensemble 3-way (B3+B5+ConvNeXt, tani do zmierzenia, wynik niepewny — brak zmierzonej interakcji B5×ConvNeXt), stacking/meta-learner zamiast stałej wagi (droższy, ale celuje bezpośrednio w `nev→mel`, patrz rozważania wyżej).

### Audyt: czy Stage B jeszcze da się podkręcić — research + weryfikacja wycieku danych (2026-08-29)

**Kontekst:** przed decyzją "kontynuować Stage B czy przejść do Stage C" zrobiony głęboki research (WebSearch, źródła cytowane) porównujący obecny wynik B3+ConvNeXt (84,2% acc / 0,88 mel recall / mel→nev 14 / nev→mel 27, wszystko /200) z literaturą:
- Oficjalny leaderboard ISIC 2019 (prawdziwy blind test): balanced accuracy 0,636, czułość melanoma 59,4% — dużo niżej niż nasze liczby, ale to inny (zewnętrzny) test set.
- Dermatolodzy vs AI, przegląd systematyczny 13 badań (*npj Digital Medicine* 2024): AI śr. 84,87% specyficzności vs dermatolodzy 64,24%. Nasze `nev→mel`=13,5% (czyli 86,5% specyficzności na tej parze) już powyżej średniej AI i mocno powyżej dermatologów.
- Jedyna nieprzetestowana technika z realnym wsparciem: fuzja metadanych (wiek/płeć/lokalizacja) — Gessert i in. (arXiv:1910.03910) wygrali obie konkurencje ISIC 2019 tak; Pacheco & Krohling: +2,22pp na ISIC2019, +10,43pp na PAD-UFES-20. Ale to wymaga zmiany produktowej (zbieranie metadanych od użytkownika w `/analyze`), nie tylko treningu.
- **Werdykt: malejące zwroty dla dalszego tuningu ensembli/architektur — rekomendacja przejścia do Stage C.**

**Ale research zasygnalizował realne ryzyko:** audyt z 2026 (ResearchGate, "Evaluation Integrity in Hybrid Quantum-Classical Skin Lesion Classification") wykazał, że HAM10000 ma wiele zdjęć tej samej fizycznej zmiany (`lesion_id`) rozrzuconych między splitami przy naiwnym podziale po pojedynczym obrazku — 22,8% zmian w HAM10000 przekracza granice train/test, co koreluje z zawyżonymi wynikami w publikacjach. Nasz kod (`train_balanced_ham_isic_colab.py`, `train_efficientnet_cls_colab.py`) nigdzie nie używa `lesion_id` — split jest czysto per-obrazek.

**Nowy skrypt audytowy:** `backend/colab/audit_lesion_split_colab.py` (osobny plik, tylko pomiar, bez retreningu) — grupuje obrazki po `lesion_id` z HAM10000/ISIC2019(*Metadata*.csv, jeśli dostępny na danym mirrorze Kaggle)/PAD-UFES-20, buduje nowy split `lesion_safe_cls` gdzie cała zmiana ląduje w jednym splicie, i przepuszcza już wytrenowane `best_efficientnet_b3.pt`+`best_convnext_tiny.pt` (solo + ensemble 0,5/0,5, dokładnie preprocessing/blend jak w `backend/main.py`) przez nowy test-split.

**Wynik uruchomienia, run 1 — max-test-per-class=200 (2026-08-29):**
- **Skala wycieku potwierdzona i większa niż w cytowanym audycie** — u nas (HAM10000+ISIC2019+PAD-UFES-20 łącznie) 48,8%–82,4% obrazków w każdej klasie należy do zmiany mającej >1 zdjęcie w zbiorze (np. melanoma 82,4%, basal_cell_carcinoma 79,8%, melanocytic_nevus 48,8%). Pełne statystyki per klasa (`n_groups`, `n_multi_image_groups`, `max_group_size`) w `manifest.json`.
- Po korekcie (`lesion_safe`, mianownik nevusa=200): `nev→mel` 27/200 (13,5%) → 16/200 (8,0%), potwierdzone niezależnie w obu modelach solo (B3: 30→20, ConvNeXt: 35→19). `mel→nev` 14/200 (7,0%) → 14/218 (6,4%, inny mianownik przez granulację grup) — bez zmian. Wygenerowany na to wrażenie "faktycznie lepiej", ale...

**Podniesiony `--max-test-per-class` do 500 (żeby sprawdzić istotność statystyczną) — run 2 (2026-08-29):** przy n=502 (nevus) / n=457 (melanoma) wynik **odbił w stronę baseline'u**: `nev→mel` 50/502 = 9,96% (nie 8,0%), `mel→nev` 28/457 = 6,1% (stabilne, spójne z run 1). Two-proportion z-test (baseline 27/200 vs lesion-safe 50/502): z≈1,36, p≈0,175 — **mniej istotne statystycznie niż w run 1** (tam p≈0,075), mimo większej próby, bo różnica bezwzględna się skurczyła. To klasyczna regresja do średniej — pierwszy (mały) pomiar był częściowo szczęśliwym trafieniem.

**Poprawiony, ostateczny wniosek:** `nev→mel` na lesion-safe splicie **nie różni się statystycznie istotnie** od udokumentowanego baseline'u (13,5% vs ~10%, mieści się w normalnej zmienności losowej przy tej wielkości próby). `mel→nev` i melanoma recall stabilne we wszystkich pomiarach. **Brak dowodów, że wyciek danych zawyżał zgłaszane liczby — baseline (84,2% acc / 0,88 mel recall / mel→nev 14/200 / nev→mel 27/200) broni się przy pełnej, rygorystycznej weryfikacji.** Nie ma też dowodu na ukrytą poprawę — to bardziej "status quo potwierdzone", niż "odkryliśmy że jest lepiej". Accuracy z lesion-safe splitu (90%) **nigdy nie było bezpośrednio porównywalne** z 84,2% (różna, niezbalansowana liczność klas — rzadkie klasy typu dermatofibroma/vascular_lesion mają tam dużo mniejszy test z braku unikalnych zmian) — **nie zastępuje, nie unieważnia i nie podnosi udokumentowanego wyniku 84,2%.**

**Decyzja: zamykamy temat dalszego podkręcania Stage B. Przechodzimy do Stage C.**

**Aktualizacja 2026-09-13:** Stage C ostatecznie porzucony, zanim prace się rozpoczęły. Projekt zostaje przy Stage A + B. Zamiast Stage C zrobiony refaktor frontendu (sekcja 7).

**Korekta 2026-09-13: powyższy audyt jest wadliwy metodologicznie, a wniosek „baseline się broni” jest nieważny.** `audit_lesion_split_colab.py` losuje *nowy* podział z całej puli zdjęć, a potem ocenia na nim checkpointy wytrenowane na *starym* podziale (`balanced_yolo_cls`). Nowy test nie wyklucza zdjęć, które były w starym zbiorze treningowym. Szacunkowy odsetek zdjęć testowych audytu, które model widział w treningu (≈ `train_written` / `raw_total` z `manifest.json`): melanoma ~66%, BCC ~72%, rogowacenie ~80%, łagodna keratoza ~86%, włókniak ~79%, naczyniowe ~80%, znamię ~23%. Objaw w wynikach: ConvNeXt-Tiny solo na teście audytu 93,1% accuracy i recall czerniaka 0,95, wyraźnie więcej niż na czystym teście. Poprawny pomiar dla już wytrenowanych modeli: podzbiór *oryginalnego* testu, z którego usunięto zdjęcia zmian mających jakiekolwiek zdjęcie w train/val. Robi to `evaluate_clinical_metrics_colab.py`. Z opcją `--lesion-safe-dir` policzy też faktyczny odsetek zanieczyszczenia testu audytu, zamiast szacunku.

### Ocena na tle literatury (2026-09-13) i plan pomiaru

Research (WebSearch, źródła w rozmowie i poniżej) wskazał, że projekt odstaje od aktualnych badań nie liczbami, tylko **siłą dowodów**: wszystkie wyniki to test retrospektywny na tym samym rozkładzie co trening.
- Metaanaliza prospektywna (JAMA Dermatology 2026, 11 badań): AI czułość 80,9% / specyficzność 75,6%, dermatolodzy 78,6% / 75,2%, dermatolodzy z AI 91,9% / 83,7% (1 badanie). Retrospektywna (npj Digit. Med. 2024): AI 87,0% / 77,1%. Nasze liczby są lepsze od prospektywnych, co jest typowym objawem testu in-distribution, a nie przewagi.
- Spadek na zdjęciach ze smartfona: AUROC 0,90 (gabinet specjalisty) -> 0,81 (smartfon), metaanaliza 2025. DDI: czołowe modele tracą 27-36% ROC-AUC na zdjęciach klinicznych o różnych fototypach.
- Czołówka: PanDerm (Nature Medicine 2025, model fundamentalny, 2 mln zdjęć), DERM (Skin Analytics, CE klasy III, czułość na czerniaka 97%, zdjęcia telefonem z nakładką dermatoskopową, specyficzność ok. 28-38% dla BCC/SCC w DERM-003).
- Największe luki: niezgodność modalności (trening na dermatoskopii, UI zbiera zdjęcia z telefonu), brak klasy SCC, argmax zamiast progu pod czułość, brak klasy „inne”, brak kontekstu pacjenta/metadanych, raportowania per fototyp i pomiaru end-to-end ze Stage A.

**Nowy skrypt `backend/colab/evaluate_clinical_metrics_colab.py`** (sam pomiar, bez treningu; funkcje metryk i grupowanie po `lesion_id` przetestowane lokalnie na danych syntetycznych):
- kontrola zgodności: accuracy na oryginalnym teście musi odtworzyć 84,2% (±1 pp)
- podział wyników: dermatoskopia (`ISIC_*`) vs zdjęcia kliniczne ze smartfona (`PAT_*`, PAD-UFES-20). Uwaga: w PAD jest mało czerniaków (szerokie CI), a zdjęcia robili lekarze, więc spadek to raczej dolna granica
- podzbiór lesion-clean oryginalnego testu (poprawna weryfikacja wycieku)
- AUROC i pAUC ISIC 2024 (>80% TPR) z bootstrapowym CI dla zadań `malignant` (mel+BCC), `needs_consultation` (+AK, zgodnie z poziomami ryzyka w UI) i `melanoma`
- punkty pracy dla czułości 90/95/98% (próg z val, ocena na teście): specyficzność, fałszywe alarmy na 100 łagodnych, łagodne wskazania na wykryty nowotwór przy częstości 1% i 5%, porównanie z obecną regułą argmax
- kalibracja (ECE, wykres) i skuteczność flagi niepewności (ile pominiętych nowotworów łapie)

#### Wyniki (Colab, 2026-09-13)

Uruchomienie: split `balanced_yolo_cls` odbudowany od zera z Kaggle; kontrola zgodności przeszła (accuracy 0,8424 vs 0,842), więc split i checkpointy pasują. Metadane `lesion_id` znalezione dla HAM10000, ISIC 2019 i PAD-UFES-20 (lookup 24 922 zdjęć, bez ostrzeżeń). `--lesion-safe-dir` nieużyty. Pliki: `clinical_metrics_summary.json`, `roc_malignant_by_modality.png`, `reliability_original_test.png` (katalog główny repo, nieśledzone).

**1. Wyciek po `lesion_id` jest realny i zawyżał wyniki dla czerniaka.** 637/1028 (62%) zdjęć oryginalnego testu należy do zmian, które mają zdjęcie w train/val: melanoma 154/200, BCC 161/200, rogowacenie 113/179, keratoza 126/200, włókniak 22/24, naczyniowe 22/25, znamię 39/200.

| | oryginalny test (n=1028) | lesion-clean (n=391) |
|---|---|---|
| accuracy (inny skład klas, nieporównywalne wprost) | 0,842 [0,819-0,863] | 0,798 [0,755-0,835] |
| balanced accuracy | 0,865 | 0,863 |
| recall czerniaka | 0,880 [0,828-0,918] | **0,783 [0,644-0,877]** |
| `mel→nev` (pominięty czerniak) | 14/200 (7%) | **7/46 (15%)** |
| `nev→mel` (fałszywy alarm) | 27/200 (13,5%) | 24/161 (14,9%) |
| AUROC złośliwe (mel+BCC) | 0,954 [0,941-0,966] | **0,906 [0,865-0,943]** |
| pAUC złośliwe (maks. 0,2) | 0,166 | 0,132 |
| AUROC czerniak | 0,968 [0,955-0,981] | 0,912 [0,864-0,957] |

Porównanie recall per klasa: zdjęcia lesion-clean vs zdjęcia z „wyciekiem” w tym samym teście (test Fishera): **czerniak 36/46 = 78,3% vs 140/154 = 90,9%, p = 0,035 (istotne)**. Pozostałe klasy bez istotnej różnicy: BCC 94,9% vs 94,4%, rogowacenie 74,2% vs 76,1%, keratoza 77,0% vs 80,2%, znamię 79,5% vs 87,2% (p = 0,36). Wniosek: wyciek zawyżał głównie wynik dla czerniaka. W HAM10000 czerniaki mają najwięcej zdjęć tej samej zmiany, więc model „rozpoznawał” konkretne zmiany zamiast uogólniać. `nev→mel` się nie zmienia, więc problem fałszywych alarmów był realny od początku. Zastrzeżenie: podzbiór lesion-clean nie jest losowy (zmiany z jednym zdjęciem mogą się systematycznie różnić), a n dla czerniaka to tylko 46.

**Nowy uczciwy baseline Stage B (lesion-clean):** AUROC złośliwe ~0,91, recall czerniaka ~0,78, `mel→nev` ~15%, `nev→mel` ~15%. Udokumentowane 84,2% / 0,88 / 14 / 27 były zawyżone przez wyciek dla czerniaka i nie powinny być dalej używane jako główna liczba. Na tle literatury: AUROC ~0,91 to poziom AI w warunkach specjalistycznych z metaanalizy (0,90), a czułość/specyficzność dla czerniaka przy argmax (0,78 / 0,92) jest zbliżona do zbiorczych wyników AI z badań prospektywnych (80,9% / 75,6%). Projekt jest więc na poziomie literatury, a nie powyżej niej.

**2. Punkty pracy (złośliwe, lesion-clean).** Obecna reguła argmax: czułość 0,871, specyficzność 0,853. Progi dobrane na val pod 90/95/98% czułości dały na czystym teście tylko 0,859 / 0,882 / 0,941, bo **val też ma wyciek**, więc progi są zbyt optymistyczne. Koszt podniesienia czułości: ~0,94 czułości oznacza specyficzność 0,546, czyli ~45 fałszywych alarmów na 100 łagodnych zmian (~48 łagodnych wskazań na wykryty nowotwór przy częstości 1%). Dla porównania DERM (CE klasy III) działa przy ~97% czułości i ~30-38% specyficzności dla BCC/SCC. Decyzja o zmianie logiki backendu wstrzymana do czasu, gdy będzie val bez wycieku.

**3. Zdjęcia ze smartfona (PAD-UFES-20): pytanie pozostaje bez odpowiedzi.** Oryginalny test ma 131 zdjęć, w tym 1 czerniaka; lesion-clean ma 78 zdjęć i 0 czerniaków. AUROC złośliwe (głównie BCC): smartfon 0,918 [0,856-0,970] vs dermatoskopia 0,958 (oryginalny test), a na lesion-clean 0,893 vs 0,906. Przedziały się pokrywają. Dodatkowo PAD-UFES-20 był w treningu, więc to nie jest test zewnętrzny. Do sprawdzenia spadku na zdjęciach z telefonu potrzebny jest zewnętrzny zbiór (DDI albo własne zdjęcia).

**4. Kalibracja: model jest niedopewny (underconfident).** ECE 0,167. W każdym przedziale accuracy jest wyższa niż pewność, np. pewność ~0,64 to ~87% trafień, a ~0,77 to ~95%. To typowe dla uśredniania ensemble i ważonej straty. Skutek: flaga niepewności (próg 0,65 / margines 0,1) włącza się na 34-35% zdjęć. Jest informatywna (accuracy 0,94 bez flagi vs 0,64 z flagą na oryginalnym teście, 0,90 vs 0,61 na lesion-clean), ale na lesion-clean łapie tylko **6 z 11 pominiętych nowotworów** (na oryginalnym 22/29). Temperature scaling (T < 1) i ponowne dobranie progów miałoby sens, ale też dopiero na val bez wycieku.

**Wnioski i następne kroki:**
- [x] **Najważniejsze:** przetrenować Stage B (B3 + ConvNeXt-Tiny) na splicie grupowanym po `lesion_id`: zrobione 2026-09-13 (`train_lesion_grouped_ensemble_colab.py`), wyniki i dalsze kroki w sekcji „Następny krok” na górze pliku
- [ ] Na tym splicie: temperature scaling, próg „ryzyka” pod czułość wybrany na czystym val, ponowne dobranie progu flagi niepewności
- [ ] Walidacja zewnętrzna (DDI) dla pytania o zdjęcia kliniczne/telefon
- [ ] Zaktualizować liczby w README/UI/rozmowach: używać baseline'u lesion-clean, nie 84,2%

### Ograniczenie produkcyjne: RAM na VPS

> Archiwum: sekcja dotyczyła wdrożenia Stage C. Po jego porzuceniu obecny pipeline A+B mieści się w 2.25 GB RAM i ograniczenie nie jest aktywne.

Serwer produkcyjny działa na VPS z 2.25 GB RAM. Obecny pipeline (YOLOv8n + YOLOv8-cls) się w tym mieści bez problemu, to małe modele. EfficientNet-B0/B3 dla Stage B też się zmieści, porównywalny rozmiar do dzisiejszego backbone'u.

Problem to Stage C z MedSigLIP: 400M parametrów, to ~1.6 GB samych wag w fp32 (~800 MB w fp16), do tego aktywacje, proces FastAPI i system. Trzymając to obok już wczytanych Stage A/B w pamięci, na 2.25 GB się nie zmieści, zwłaszcza przy więcej niż jednym równoległym requeście. Derm Foundation jest lżejszy, ale też wyraźnie cięższy niż to, co jest teraz.

Zanim wdrożę Stage C na tym VPS, wybieram jedno z:
1. Kwantyzacja int8 modelu Stage C (ONNX Runtime / `torch.quantization`), realnie schodzi z ~1.6 GB do ~400 MB wag.
2. Lazy loading, Stage C wczytywany do pamięci tylko na czas obsługi requestu i zwalniany, kosztem wyższej latencji pierwszego zapytania po "cold" stanie.
3. Stage C jako osobny serwis poza tym VPS (np. Cloud Run / HF Inference Endpoint), VPS zostaje tylko przy Stage A/B jak dziś.
4. Do wersji produkcyjnej Stage C brać EfficientNet zamiast MedSigLIP, nawet jeśli MedSigLIP wygra eksperyment jakościowo na Colabie, empiryczne porównanie z `--backbone` zostaje, ale decyzję o wdrożeniu podejmuję też pod kątem tego, co się zmieści w 2.25 GB.
5. Upgrade VPS do min. 4 GB, najprostsze rozwiązanie, jeśli budżet na to pozwoli.

---

## 4. Niezbalansowanie klas, kalibracja, sprawiedliwość (fairness)

- **Niezbalansowanie:** nowe klasy będą mieć rzędy wielkości mniej danych niż `melanocytic_nevus`. Techniki: ważona funkcja straty / focal loss, class-balanced sampling, mocna augmentacja dla klas mniejszościowych.
- **Kalibracja progów:** obecne `DERMAVISION_CLASSIFICATION_THRESHOLD` / `DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD` były dobrane pod 7-klasowy, stosunkowo zbalansowany model. Przy większej i bardziej niezbalansowanej liczbie klas stosuję temperature scaling po treningu, żeby confidence nadal miało sens jako sygnał niepewności.
- **Stronniczość względem odcienia skóry.** To udokumentowany, poważny problem w literaturze dermatologii AI. Modele trenowane głównie na jasnej karnacji (a HAM10000/ISIC pochodzą w większości z Austrii/Australii, czyli populacji w większości jasnoskórych) systematycznie gorzej radzą sobie na ciemniejszych typach skóry. Badania z lat 2024–2025 pokazują istotnie niższą czułość/swoistość wykrywania czerniaka dla Fitzpatrick III–VI wobec I–II.
  - Dlatego SCIN jest tu szczególnie wartościowy, bo ma metadane Fitzpatrick + Monk Skin Tone dla każdego zdjęcia. *(Archiwum: SCIN odpadł razem ze Stage C. Ograniczenie dla Stage A/B pozostaje realne i jest jawnie komunikowane w stopce UI.)*
  - Raportuję metryki osobno dla każdej grupy odcienia skóry, nie tylko zagregowaną dokładność. Stosuję stratyfikowany podział train/val/test po odcieniu skóry i dokumentuję jawnie to ograniczenie w interfejsie/README, biorąc pod uwagę skład obecnych danych.

---

## 5. Skrypty Colab

> Archiwum (Stage C porzucony 2026-09-13): plan `train_diffuse_conditions_colab.py` i przegląd SCIN poniżej nie są realizowane. Aktualna lista skryptów Stage A/B jest w `CLAUDE.md` i `README.md`.

Planowany (nigdy nie utworzony) plik: `backend/colab/train_diffuse_conditions_colab.py`.

Poprzedza go `backend/colab/explore_scin_dataset.py` (już gotowy), który pobiera `scin_cases.csv`/`scin_labels.csv` bezpośrednio przez HTTPS (publiczny bucket, bez `gsutil`/auth) i liczy realne rozkłady klas oraz pokrycie Fitzpatrick/Monk. Wyniki z niego już wykorzystane w sekcji 1. Skrypt umie też pobrać (`--sample-images N`) próbkę obrazów per klasa i sprawdzić rozdzielczość/typ ujęcia.

Z przeglądu próbki obrazów (5 na klasę) wynika kilka rzeczy istotnych dla treningu:
- Rozdzielczości są nierówne (od ok. 350x600 do 810x1080), więc resize/crop do stałego rozmiaru wejścia to obowiązkowy krok w pipeline.
- Część zdjęć ma czarne, ręcznie narysowane obszary zasłaniające elementy identyfikujące (biżuteria, ekrany, tablice rejestracyjne w tle). To celowa anonimizacja po stronie SCIN, ale model nie powinien się "nauczyć" traktować czarnych plam jako cechy diagnostycznej, więc trzeba to mieć na uwadze przy augmentacji (np. unikać augmentacji, które by tę maskę imitowały losowym cutout w innym miejscu).
- To zdjęcia robione telefonem w warunkach domowych/codziennych (wnętrze samochodu, różne tła, różne oświetlenie), nie zdjęcia kliniczne/dermoskopowe jak HAM10000/ISIC. Realny gap domenowy względem obecnego Stage A/B, który trzeba uwzględnić przy doborze augmentacji i przy interpretacji wyników walidacji.

Zakres porzuconego `train_diffuse_conditions_colab.py` (Stage C, archiwum, nie realizujemy):
- ~~Pobieranie SCIN z Google Cloud Storage~~ — porzucone
- [x] Pobieranie PAD-UFES-20 (Mendeley Data lub kolekcja ISIC Archive) jako dodatku do Stage B — zrobione, w istniejących skryptach Stage B (`train_balanced_ham_isic_colab.py`, `train_efficientnet_cls_colab.py`)
- ~~Split stratyfikowany po klasie i odcieniu skóry (SCIN)~~ — porzucone
- ~~Tryb `--backbone efficientnet|medsiglip`~~ — porzucone
- ~~Eksport ONNX i raport metryk per Fitzpatrick/Monk~~ — porzucone

Osobno, dla Stage B (barwnikowe, już wdrożone), zrobione w tej iteracji:
- [x] `train_efficientnet_cls_colab.py` — fine-tuning EfficientNet-B0/B3 przez `timm`, samodzielny (paste-into-one-cell), buduje split sam jeśli nie istnieje
- [x] Zmierzony baseline YOLOv8n-cls (`test_metrics.json`) i YOLO26n-cls (`test_metrics_yolo26n.json`)
- [x] Wytrenowany i zmierzony EfficientNet-B0 (`test_metrics_efficientnet_b0.json`) i EfficientNet-B3 (`test_metrics_efficientnet_b3.json`) na identycznym splicie — patrz sekcja "Baseline" wyżej
- [x] `explore_scin_dataset.py` — pobiera `scin_cases.csv`/`scin_labels.csv`, liczy realne rozkłady klas i pokrycie Fitzpatrick/Monk (wyniki w sekcji 1; po porzuceniu Stage C plik zostaje tylko jako archiwum)
- [x] Później: ConvNeXt-Tiny, ensemble B3+ConvNeXt (produkcja), audyt `lesion_id` (`audit_lesion_split_colab.py`), próba Stage A z `vascular_lesion` (`train_stage_a_detect_vasc_colab.py`, wycofana) — patrz sekcja 3

---

## 6. Zmiany w backendzie (`backend/main.py`, `requirements.txt`)

- [x] Dodać `timm` do `requirements.txt` — zrobione (commit `b3ccecc`). `transformers` dla MedSigLIP jeszcze nie dodany (Stage C nie zaimplementowany). `ultralytics` **nie** jest jeszcze ograniczony tylko do Stage A — Stage B nadal wspiera oba backendy (`yolo`/`efficientnet`) przez `DERMAVISION_CLASSIFICATION_BACKEND`, więc `ultralytics` zostaje jako zależność również dla klasyfikacji, dopóki `best_ham.pt` nie zostanie ostatecznie zastąpiony
- [x] Backend Stage B przerobiony na wymienny (`ClassifierBackend` protocol, `YoloClassifierBackend`/`EfficientNetClassifierBackend`), sterowany `DERMAVISION_CLASSIFICATION_BACKEND` — to nie było w oryginalnym planie tej sekcji, ale było niezbędne, żeby w ogóle móc porównać EfficientNet z YOLO-cls bez przepisywania `/analyze` (commit `b3ccecc`)
- ~~Zmienne środowiskowe, inferencja multi-label, pole `diffuse_predictions` i trzecia wartość `mode` dla Stage C~~ — porzucone razem ze Stage C (2026-09-13). API `/analyze` zostaje bez zmian.

## 7. Frontend — refaktor UI (2026-09-13)

Cel: odejść od wyglądu „vibe-coded” (ciemny motyw slate/cyan/emerald, jeden plik `page.tsx` na ~600 linii) na rzeczowy, kliniczny interfejs dopasowany do dermatologii. API backendu bez zmian.

**Design system**
- [x] Jasna, kliniczna paleta (tokeny Tailwind v4 w `app/globals.css`): ciepłe tło, tekst grafitowy, akcent petrol, kolory ryzyka zarezerwowane wyłącznie dla znaczenia klinicznego
- [x] Niskie ryzyko ma celowo neutralny kolor (slate), a nie zielony ✓, żeby łagodnie wyglądający wynik AI nie był odbierany jako „wszystko w porządku”
- [x] Fonty IBM Plex Sans / Plex Mono z `latin-ext` (polskie znaki). Własny znak graficzny i favicon dodane, a potem usunięte na prośbę użytkownika (zostaje sama nazwa tekstowa)
- [x] Metadane: `lang="pl"`, tytuł i opis (wcześniej domyślne „Create Next App”), usunięte pliki z szablonu create-next-app

**Logika raportu**
- [x] Trzy poziomy ryzyka (wysokie / podwyższone / niskie) zamiast binarnego `URGENT_LABELS`. `actinic_keratoses` (zmiana przedrakowa) była wcześniej pokazywana z zielonym ✓
- [x] **Naprawiony błąd:** przy kilku wykrytych zmianach sekcja „Inne możliwości” pokazywała *inne zmiany*, a nie diagnostykę różnicową. Frontend ignorował `detections[].top_predictions`. Teraz każda zmiana ma własną kartę z top-3
- [x] Numerowane ramki na zdjęciu powiązane z kartami zmian (klik podświetla), pozycjonowane procentowo, więc nie rozjeżdżają się przy zmianie rozmiaru okna (wcześniej liczone jednorazowo w pikselach)
- [x] Karta zmiany: nazwa PL + łacińska, kod ICD-10, opis kliniczny, pewność modelu z zaznaczonym progiem, diagnostyka różnicowa z oznaczeniem kategorii wysokiego ryzyka
- [x] Podsumowanie raportu: zalecenie wg najwyższego poziomu ryzyka wśród wykrytych zmian. Przy niepewnym wyniku z kategorią wysokiego ryzyka w diagnostyce różnicowej pokazywane jest dodatkowe zalecenie konsultacji
- [x] Ekran „nie zlokalizowano zmiany” jawnie informuje, że brak wykrycia nie oznacza braku zmiany (znany problem Stage A z `vascular_lesion`)
- [x] Opcja wydruku raportu, znacznik czasu wygenerowania

**UX**
- [x] Kroki z etykietami (Zdjęcie → Weryfikacja → Raport), układ dwukolumnowy na desktopie, jednokolumnowy na mobile
- [x] Kwadratowa ramka kadru z przyciemnieniem otoczenia; kadrowanie liczone z tej samej geometrii (`lib/capture.ts`)
- [x] Obsługa braku dostępu do aparatu (wcześniej brak komunikatu), zoom sprzętowy odczytywany z `onUserMedia` zamiast odpytywania co 800 ms
- [x] Upload przez drag & drop z walidacją typu (JPEG/PNG/WebP) i rozmiaru (15 MB)
- [x] Błędy API pokazywane w interfejsie z możliwością ponowienia, zamiast `alert()`
- [x] Lista kontrolna jakości zdjęcia przed analizą, reguła ABCDE, stopka z zastrzeżeniem, opisem pipeline'u, ograniczeniami (dane głównie dermatoskopowe, jasne fototypy) i informacją o prywatności

**Struktura**
- [x] `app/page.tsx` jako Server Component; logika w `components/analysis/*` (client), dane i helpery w `lib/`, zoom w `hooks/use-camera-zoom.ts`
- [x] Zweryfikowane: `npm run lint`, `tsc --noEmit`, `npm run build`, zrzuty ekranu desktop/mobile na atrapie API (2 zmiany z niepewnością oraz brak wykrycia)

**Poprawki 2026-09-13 (druga runda, na prośbę użytkownika)**
- [x] Zmiana nazwy projektu na **DermaFoto** (UI, metadane, tytuł API, dokumentacja). Stara nazwa zostaje tylko w identyfikatorach technicznych: `DERMAVISION_*`, nazwy kontenerów, ścieżki Colaba/Drive
- [x] Usunięta ikona aplikacji (znak w nagłówku i favicon), nagłówek to sama nazwa tekstowa
- [x] Większe i lepiej widoczne przyciski „Zrób zdjęcie” i „Galeria”:
  - telefon: stały dolny pasek w zasięgu kciuka, migawka 76 px na środku i przycisk galerii obok. Bez aparatu pasek zmienia się w jeden szeroki przycisk „Wybierz zdjęcie z galerii”. Treść dostaje dolny padding przez `body:has([data-mobile-actions])`, z obsługą `safe-area-inset-bottom` (iPhone)
  - tablet/desktop: dwa przyciski 56 px pod podglądem aparatu; przeciąganie zdjęcia działa na cały podgląd
  - na telefonie podgląd aparatu jest kwadratowy (jak ramka kadru), więc migawka mieści się na pierwszym ekranie nawet przy 360x740
- [x] Nowe, prostsze teksty w całym UI (druga osoba, mniej żargonu: np. „Inne możliwości” zamiast „Diagnostyka różnicowa”, „Wynik” zamiast „Raport”), bez pauz i półpauz, tylko zwykły łącznik
- [x] Zweryfikowane: lint, build, zrzuty ekranu 360/390 px (sam ekran i cała strona) oraz 1440 px

Do rozważenia później:
- [ ] Per-zmianowa flaga niepewności z backendu (dziś `uncertain`/`reasons` są globalne dla całego zdjęcia; karta zmiany pokazuje tylko „poniżej progu” na podstawie `threshold`)
- [ ] Test na realnym backendzie z modelami (lokalnie nie ma zainstalowanego `ultralytics`, UI weryfikowany na atrapie API)

## 8. Walidacja, ewaluacja, disclaimer

- [x] Zbiór testowy trzymany osobno, stratyfikowany po klasie (split w skryptach Stage B). Test lesion-safe z audytu `lesion_id` okazał się zanieczyszczony zdjęciami treningowymi (patrz korekta w sekcji 3)
- [ ] Metryki kalibracji, AUROC/pAUC, punkty pracy pod czułość i poprawny test lesion-clean dla wdrożonego ensemble: skrypt `evaluate_clinical_metrics_colab.py` gotowy, czeka na uruchomienie
- [x] Rozszerzony disclaimer w UI: brak diagnozy, nie zastępuje badania ani dermatoskopii, ograniczenia danych treningowych (2026-09-13)
- ~~Metryki per Fitzpatrick/Monk (SCIN)~~ — porzucone razem ze Stage C

---

## Źródła

- DermNet NZ, regulamin, zakaz treningu AI: https://dermnetnz.org/image-licence
- SCIN dataset (Google Research): https://github.com/google-research-datasets/scin
- SCIN, ogłoszenie Google Research: https://research.google/blog/scin-a-new-resource-for-representative-dermatology-images/
- PAD-UFES-20 (ISIC Archive collection, CC-BY): https://api.isic-archive.com/collections/406/
- PAD-UFES-20 (Mendeley Data): https://data.mendeley.com/datasets/zr7vgbcyr2/1
- Fitzpatrick17k dataset: https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/Fitzpatrick17k.md
- Derm Foundation model card (Google HAI-DEF): https://developers.google.com/health-ai-developer-foundations/derm-foundation/model-card
- MedSigLIP model card (Google HAI-DEF): https://developers.google.com/health-ai-developer-foundations/medsiglip
- Skin Lesion Classification: A Transfer Learning Approach Using EfficientNets: https://www.researchgate.net/publication/341652465_Skin_Lesion_Classification_A_Transfer_Learning_Approach_Using_EfficientNets
- Multiclass skin cancer classification using EfficientNets (ScienceDirect): https://www.sciencedirect.com/science/article/pii/S2772528621000340
- Scalp psoriasis vs. seborrheic dermatitis, dermoscopic deep learning: https://pmc.ncbi.nlm.nih.gov/articles/PMC9669613/
- AI-generated dermatologic images show deficient skin tone diversity (JEADV 2025): https://onlinelibrary.wiley.com/doi/10.1111/jdv.20849
- Artificial intelligence in dermatology: skin of color, challenges (Int. J. Dermatology 2024): https://onlinelibrary.wiley.com/doi/10.1111/ijd.17076
- SD-198 origin (DermQuest), Sun et al. 2016: https://www.semanticscholar.org/paper/A-Benchmark-for-Automatic-Visual-Classification-of-Sun-Yang/cf6d04a970ad89de2f36c64af269e5e1e1f9c9ef

---

## ✅ Ukończone wcześniej
- [x] Podstawowa integracja z kamerą
- [x] Upload zdjęć z dysku
- [x] Dwuetapowy pipeline detekcja → klasyfikacja (7 klas HAM10000)
- [x] Migracja treningu na Google Colab
