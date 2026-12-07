# DermaFoto: Roadmap i dziennik eksperymentów

> **Pliki wyników** (`test_metrics*.json`, podsumowania JSON, wykresy) leżą w `results/stage_b/<data>_<eksperyment>/`, a nieużywane wagi w `models/archive/`. Indeks jest w `results/README.md`. Nazwy plików wymienione niżej odnoszą się do tych folderów.
>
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
  - [x] ~~Dokończyć porównanie z produkcją osobnym uruchomieniem~~: zastąpione przez run 2 (`train_improved_ensemble_colab.py` z `--baseline-dir` i `--production-dir`), który porównuje run 1, run 2 i produkcję na tych samych zdjęciach
  - [x] ~~Decyzja o wdrożeniu wag z runu 1~~: przeniesiona do runu 2, niżej

### Run 2: poprawiony ensemble + decyzja ensemble czy jeden model (skrypt gotowy 2026-09-14, NIE uruchomiony)

**Decyzja 2026-09-14:** zamiast osobnych eksperymentów (TTA, pakiet przeciw przeuczeniu, losowanie po zmianach) jeden skrypt `backend/colab/train_improved_ensemble_colab.py`, który poprawia oba modele ensemble i jednocześnie mierzy wszystko, co potrzebne do rozstrzygnięcia „ensemble czy jeden model”. Uruchomienie z `--production-dir` zastępuje też osobne porównanie z produkcją z runu 1.

**Dlaczego nie da się tego rozstrzygnąć dziś:** jedyne porównanie ensemble z pojedynczymi modelami jest ze starego splitu z wyciekiem (ConvNeXt solo 84,2% = ensemble 84,2%, różnice mel→nev/nev→mel w granicach szumu), a run 1 policzył na czystym teście tylko ensemble. Literatura: ensemble zwykle wygrywa na ISIC i lepiej znosi zmianę rozkładu ([soft voting 2025](https://arxiv.org/html/2512.20431), [medRxiv 2025](https://www.medrxiv.org/content/10.1101/2025.08.20.25334101v3.full)), ale kosztuje ~2x CPU i ~2x czas eksperymentów.

**Zmiany treningu względem runu 1** (kilka naraz, bo celują w jedną przyczynę: zapamiętywanie nielicznych zmian treningowych):
- brak limitu 3000 zdjęć treningowych na klasę (więcej unikalnych zmian, głównie znamion i czerniaków); val/test identyczne jak w runie 1, sprawdzane w kodzie
- losowanie zbalansowane po klasach i jednorodne po zmianach (zmiana z 10 zdjęciami nie waży 10x więcej), zamiast wag klas w funkcji straty
- augmentacje wzorowane na zwycięzcy SIIM-ISIC 2020 ([repo](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution)): 8 orientacji (obroty o 90° + odbicia), przesunięcie/skala/obrót, kolor, rozmycie, cutout; [Perez i in. 2018](https://arxiv.org/abs/1809.01442): geometria + kolor dają najstabilniejszy zysk
- AdamW z weight decay 0,05, stochastic depth, EMA wag, 15 epok z rozgrzewką i cosine (jak zwycięzca SIIM-ISIC), wybór checkpointu po balanced accuracy na czystym val
- po treningu, dopasowane wyłącznie na czystym val: TTA x8, temperatura per model, waga ensemble, temperatura ensemble, progi czułości
- świadomie bez mixup/cutmix (zwycięzca ich nie używał) i bez zmiany wag wstępnych na ImageNet-21k ([brak zysku na HAM10000 w porównaniu ViT](https://arxiv.org/pdf/2112.12748))

**Ochrona przed wyciekiem** (przed treningiem; wykluczenia tylko usuwają zdjęcia z val/test, więc checkpointy z runu 1 zostają porównywalne):
1. rozłączność grup zmian między splitami (asercja, bieg staje przy naruszeniu)
2. PAD-UFES-20 po pacjencie: zdjęcia pacjenta, który ma jakiekolwiek zdjęcie w train, wypadają z val/test
3. prawie-duplikaty (pHash w 8 orientacjach): kopie przeskalowane/przekodowane/odbite pod inną nazwą, bez `lesion_id`, wypadają razem z pozostałymi zdjęciami tej zmiany
4. audyt embeddingów pod kątem „ta sama zmiana, inne zdjęcie, brak metadanych”: próg kalibrowany na 1% fałszywych trafień, raport odsetka powyżej progu vs 1% oczekiwanego, czułość detektora na znanych parach i metryki na podzbiorze „strict” bez podejrzanych zdjęć
5. temperatury, wagi, progi i wybór najlepszego pojedynczego modelu tylko na val; test liczony raz

Przetestowane lokalnie na syntetycznych danych w układzie Kaggle z podłożonymi wyciekami: wszystkie 9 kopii w różnych splitach i 15/15 zdjęć pacjentów PAD wykluczone, zero fałszywych wykluczeń (jedno „podejrzane” okazało się drugim zdjęciem zmiany, której kopia przeszła do innego splitu, co dało poprawkę z propagacją na całą zmianę). Wznawianie po ubiciu procesu działa, checkpointy wczytują się loaderem backendu. Test wyłapał i naprawił 4 błędy przed Colabem (m.in. werdykt ignorował pogorszenie mel→nev).

**Co mierzy dla decyzji:** dla B3, ConvNeXt i ensemble (surowo i z TTA+kalibracją): precision/recall/F1 per klasa z CI, AUROC per klasa, macierze pomyłek i największe pomyłki, AUROC/pAUC dla złośliwe/konsultacja/czerniak, punkty pracy, ECE, flaga niepewności, dermatoskopia vs smartfon. Porównania ze sparowanym bootstrapem: nowy vs run 1 (też przy identycznym post-processingu, żeby oddzielić efekt treningu), nowy vs produkcja na podzbiorze fair, ensemble vs najlepszy pojedynczy model (wybrany na val) + McNemar per klasa, komplementarność błędów i opóźnienie na CPU. Skrypt drukuje werdykty.

**Reguła decyzji (ustalona przed runem):** kluczowe metryki: AUROC złośliwe, balanced accuracy, recall czerniaka, mel→nev, nev→mel. Ensemble zostaje, jeśli jest istotnie lepszy od najlepszego pojedynczego modelu (CI różnicy nie obejmuje zera) na którejś z nich bez istotnej straty na pozostałych. Brak istotnych różnic oznacza przejście na jeden model (prościej, ~2x szybciej).

**Prognoza przed runem:** accuracy ~76-80% (run 1: 72,6%), AUROC złośliwe ~0,90-0,92 (0,886), recall czerniaka ~0,74-0,80 (0,70). Niepewna, bo zmienia się kilka rzeczy naraz. Wzrost głównie z TTA (+1-2 pp), regularyzacji i augmentacji (+2-5 pp) oraz losowania po zmianach (+1-3 pp).

- [x] Uruchomić na Colabie: zrobione 2026-09-14, **bez** `--baseline-dir` i `--production-dir` (brak porównania sparowanego z runem 1 i z produkcją). Wyniki niżej, pliki w `results/stage_b/2026-09-14_improved_ensemble_run2/`
- [x] Decyzja ensemble czy jeden model: **ensemble B3 + ConvNeXt 0,5/0,5 bez TTA** (uzasadnienie niżej)

#### Wyniki runu 2 (Colab T4, 2026-09-14)

Dane: 27 006 zdjęć, train 24 157 (run 1: 13 129), val/test identyczne jak w runie 1 (sprawdzone). Trening: B3 najlepszy w epoce 12 (val bal acc 0,754), ConvNeXt już w epoce 3 (0,760), early stop w 8. ConvNeXt nadal szybko się przeucza przy tym przepisie.

**1. Ochrona przed wyciekiem: brak dowodów na wyciek, ale dwie warstwy okazały się słabe.**
- (a) rozłączność grup zmian: 0/0/0. (b) pacjenci PAD: 64 val / 62 test wykluczone.
- (c) pHash wykluczył 106 zdjęć testu + 184 zdjęcia tych samych zmian, ale **to w większości fałszywe dopasowania**, nie duplikaty: wśród par o odległości 0 tylko 6/11 ma tę samą klasę (przy 4 bitach 16/58), jedno zdjęcie BCC „pasuje” do 6 różnych zdjęć, a rozkład odległości rośnie płynnie bez piku przy zerze. Test empiryczny (analiza `test_predictions.csv`): gdyby to były kopie zdjęć treningowych, model byłby na nich prawie bezbłędny; jest odwrotnie: accuracy ensemble 0,689 na „duplikatach” i 0,679 na zdjęciach tych samych zmian vs 0,742 na czystych (Fisher p = 0,25 i 0,09). pHash 32x32 nie rozróżnia zdjęć dermatoskopowych (ciemna plama na środku, winieta). Skutek: test niepotrzebnie zmniejszony o 25%, wyciek nie wprowadzony.
- (d) audyt embeddingów: 0,65% zdjęć testu powyżej progu vs 1% oczekiwanego (p = 0,91), ale **czułość detektora na znanych parach tej samej zmiany tylko 0,17**: podobieństwo cech ImageNet dla tej samej zmiany (mediana 0,857) jest takie samo jak dla różnych zmian (0,858). Ta warstwa nic nie wnosi.
- Wniosek: pewność opiera się na `lesion_id` + asercji rozłączności + teście, że wykluczone zdjęcia nie są „łatwiejsze”. Do poprawy w skrypcie: pHash wyłączyć albo zastąpić dokładnym hashem pliku/obrazu w wysokiej rozdzielczości; audyt embeddingów usunąć albo oprzeć na modelu dermatologicznym.

**2. Jakość: umiarkowana poprawa, nie „znaczna”.** Porównanie na **tych samych 1421 zdjęciach testu** co run 1 (niesparowane, bo run 1 nie zapisał predykcji per zdjęcie; pełny test jest rozłączny po zmianach, a punkt 1 pokazuje, że wykluczenia nie były wyciekiem):

| ensemble 0,5/0,5 bez TTA | run 1 | run 2 |
|---|---|---|
| accuracy | 0,726 | 0,735 |
| balanced accuracy | 0,722 | 0,725 |
| recall czerniaka | 0,703 | **0,780** |
| `mel→nev` (pominięty czerniak) | 53/300 | **39/300** |
| `nev→mel` (fałszywy alarm) | 35/302 | 52/302 |
| AUROC złośliwe | 0,886 | **0,906** |
| AUROC czerniak | 0,918 | **0,936** |
| ECE (kalibracja, czysty test) | 0,207 | **0,04** |
| flaga niepewności włącza się na | 87% | **35%** |

- Ranking (AUROC) +2 pp i 14 mniej pominiętych czerniaków kosztem 17 więcej fałszywych alarmów. Accuracy bez zmian.
- **Największy praktyczny zysk to kalibracja**: bez temperatury model jest dobrze skalibrowany (brak label smoothing i wag klas), więc flaga niepewności znów ma sens i wagi działają z obecnym backendem bez zmian.
- Prognoza: accuracy 76-80% **nietrafiona** (73,5%), AUROC 0,90-0,92 trafiona (0,906), recall czerniaka 0,74-0,80 trafiona (0,78).
- Na tle produkcji (lesion-clean, 2026-09-13, n=391, inny podzbiór): AUROC złośliwe 0,906 vs 0,906, recall czerniaka 0,78 vs 0,78. **Brak dowodu, że run 2 jest lepszy od produkcji w rozróżnianiu zmian**; lepszy jest w kalibracji. Potrzebne sparowane porównanie z `--production-dir`.

**3. Ensemble czy jeden model: ensemble.** Sparowany bootstrap na czystym teście (n=1069), warianty bez TTA:
- ensemble − B3: accuracy +1,8 pp, balanced acc +4,9 pp, AUROC złośliwe +0,008, AUROC czerniak +0,008 (wszystkie istotne); recall czerniaka i `nev→mel` bez istotnej różnicy. Na pełnym teście (1421) także recall czerniaka +3 pp istotnie.
- ensemble − ConvNeXt: istotnie lepszy na wszystkim, w tym recall czerniaka +5,4 pp i `nev→mel` −6,5 pp.
- Żadna metryka nie wypada istotnie lepiej dla pojedynczego modelu. Koszt: 194 ms vs 83 ms (B3) na zmianę na 2 wątkach CPU.
- Werdykt skryptu „MIXED” to artefakt porównanego wariantu: TTA + temperatura + waga 0,4 dobrana na val po NLL przesunęła punkt pracy (recall czerniaka −4 pp vs zwykły ensemble 0,5, istotnie). Na val waga 0,5 miała najwyższą balanced accuracy (0,771), więc wybór 0,5 nie jest dopasowaniem do testu.
- **TTA się nie opłaca**: AUROC +0,003 (nieistotne), 8x więcej obliczeń (1,46 s na zmianę dla ensemble), niższy recall czerniaka.

- [ ] **Skopiować `best_*_lesiongrouped_v2.pt` z `/content/dermavision_lesion_grouped/export_v2` na Drive** (run 2 też zapisał je na dysku Colaba)
- [ ] Sparowane porównanie z produkcją przed wdrożeniem: ten sam skrypt z `--production-dir`, `--skip-download`, `--phash-max-distance -1`, `--skip-embedding-audit` (trening pomijany, gdy checkpointy są w `--export-dir`)
- [x] ConvNeXt: przepis do poprawy (szczyt w epoce 3): w runie 3 (niżej)
- [x] Poprawić warstwy (c) i (d) ochrony przed wyciekiem (punkt 1): w runie 3 (niżej)

### Run 3: wyższa rozdzielczość + poprawiony ConvNeXt (skrypt gotowy 2026-09-14, NIE uruchomiony)

**Założenia przyjęte 2026-09-14:** DermaFoto to praca inżynierska. **Bez metadanych pacjenta** w UI/API (mimo że to najlepiej udokumentowany zysk) i **bez PanDerm/DermLIP** (licencja CC-BY-NC-ND). Poprawa ma przyjść z samego obrazu.

Research (źródła): [Mahbod i in. 2020](https://arxiv.org/abs/2006.14715): większa rozdzielczość daje niewielki zysk, ensemble z różnych rozdzielczości wyraźnie lepszy; zwycięzca SIIM-ISIC 2020 trenował na 384-896 px; [ConvNeXt V2](https://ar5iv.labs.arxiv.org/html/2301.00808): malejący learning rate warstwami (0,7-0,8) przy dostrajaniu małych modeli. ISIC 2020 jako dodatkowe dane ma słabe wsparcie (AUROC czerniaka 0,896 → 0,899), odłożone.

Skrypt `backend/colab/train_highres_ensemble_colab.py` (nowy plik):
- oba modele na 384 px (dane zapisane do 448 px, żeby Resize(1,14x) w backendzie miał realne piksele), batch 32, channels_last + fp16
- ConvNeXt-Tiny: layer decay 0,85 na 20 grupach warstw w timm (najniższy mnożnik lr ~0,046, sprawdzone lokalnie; odpowiednik 0,7-0,8 z ConvNeXt V2 przy ich ~12 grupach), 2 epoki rozgrzewki, stochastic depth 0,2, patience 6
- B3: 20 epok, patience 6 (w runie 2 poprawiał się jeszcze w epoce 12)
- bez TTA; ensemble 0,5/0,5 jak w backendzie; sweep wag i temperatura tylko raportowane
- reszta jak w runie 2 (brak limitu train, losowanie po zmianach, augmentacje, EMA, wd 0,05)
- **ochrona przed wyciekiem poprawiona:** (c) 256-bitowy hash DCT w 8 orientacjach z **progiem kalibrowanym na danych**: pozytywy to sztuczne kopie zdjęć treningowych (przycięte, przeskalowane, przekodowane, obrócone), tło to najbliższe zdjęcia innej zmiany i innej klasy (żeby prawdziwe kopie wewnątrz train nie udawały fałszywych dopasowań); próg dopuszcza ≤0,2% fałszywych dopasowań, raport czułości. (d) audyt embeddingów usunięty, zamiast niego test „czy wykluczone zdjęcia są łatwiejsze” (Fisher), który w runie 2 rozstrzygnął sprawę pHash
- **porównania sparowane:** run 3 vs run 2 (ensemble i każdy model osobno), ensemble 4 modeli z dwóch rozdzielczości (run 2 224 px + run 3 384 px) vs run 3, run 3 vs run 1, run 3 vs produkcja na podzbiorze fair, ensemble vs najlepszy pojedynczy (wybrany na val); pełny test (1421) i czysty; opóźnienie CPU przy 384 px; predykcje per zdjęcie z pełnymi prawdopodobieństwami 7 klas dla ensemble

Przetestowane lokalnie na syntetycznych danych: pełny przebieg, wszystkie porównania; pierwsza wersja kalibracji duplikatów sama się wyłączała, bo kopie wewnątrz train liczyły się jako fałszywe dopasowania, co dało poprawkę z tłem „inna zmiana i inna klasa”. Po poprawce: próg skalibrowany, czułość na sztucznych kopiach 0,997, wszystkie 9 podłożonych kopii w różnych splitach i 2 drugie zdjęcia tych samych zmian wykluczone, 100% dopasowań tej samej klasy. Checkpointy wczytują się loaderem backendu.

**Prognoza przed runem:** ensemble run 3 vs run 2 na czystym teście: AUROC złośliwe +0,01-0,02 (do ~0,92-0,93), balanced accuracy +2-4 pp; ConvNeXt z layer decay wyraźnie bliżej B3 niż w runie 2. Ensemble dwóch rozdzielczości może dodać jeszcze +0,005-0,01 AUROC kosztem 2x CPU. Opóźnienie ensemble na CPU wzrośnie z ~0,2 s do ~0,5-0,6 s na zmianę.

- [x] Uruchomić run 3: zrobione 2026-09-14, **bez** `--run2-dir` i `--production-dir`. Porównanie z runem 2 policzone lokalnie ze sparowanych predykcji (oba `test_predictions.csv` mają te same 1421 zdjęć; połączone po id). Pliki w `results/stage_b/2026-09-14_highres_ensemble_run3/`

#### Wyniki runu 3 (Colab T4, 2026-09-14)

Trening: B3 najlepszy w epoce 13/20 (val bal acc 0,757), ConvNeXt w epoce 9/15 (0,786; w runie 2 szczyt w epoce 3 = 0,760). ~335-350 s/epokę (run 2: 130 s).

**Ochrona przed wyciekiem:** (a) 0/0/0; (b) 64 val / 62 test; (c) próg duplikatów skalibrowany na 21 bitów przy 0,17% fałszywych dopasowań, ale **czułość na sztuczne kopie tylko 0,37** (hash nie odróżnia lekko przyciętych kopii od innych zdjęć dermatoskopowych); wykluczone 5 val / 9 test + 16 zdjęć tych samych zmian (run 2: 290 w teście). (d) test zapamiętywania: żadna grupa wykluczonych nie jest istotnie „łatwiejsza”: duplikaty 0,556 vs czyste 0,761; pacjenci PAD 0,847 vs 0,761 (p = 0,08, ale zdjęcia PAD są ogólnie łatwiejsze: smartfon na czystym teście 0,824). **Brak dowodów na wyciek.** Czysty test: 1350 zdjęć.

**Sparowane porównanie z runem 2, pełny test (1421 zdjęć, te same zdjęcia, bootstrap 2000):**

| ensemble 0,5/0,5 | run 2 | **run 3** | różnica [95% CI] |
|---|---|---|---|
| accuracy | 0,735 | **0,764** | **+3,0 pp** [+0,9, +4,9] istotne |
| balanced accuracy | 0,725 | 0,742 | +1,8 pp [−0,4, +4,2] nieistotne |
| AUROC złośliwe | 0,906 | **0,921** | **+0,015** [+0,006, +0,024] istotne |
| AUROC czerniak | 0,936 | **0,945** | **+0,010** [+0,003, +0,017] istotne |
| recall czerniaka | 0,780 | **0,837** | **+5,7 pp** [+1,7, +9,7] istotne |
| `mel→nev` (pominięty czerniak) | 13,0% (39/300) | **8,0%** (24/300) | **−5,0 pp** istotne |
| `nev→mel` (fałszywy alarm) | 17,2% | 21,2% (64/302) | +4,0 pp istotnie **gorzej** |

McNemar: 125 zdjęć poprawnych tylko w runie 3, 83 tylko w runie 2, p = 0,004. Na czystym teście (1350) wyniki praktycznie identyczne.

Względem runu 1 (te same zdjęcia, niesparowane): accuracy 72,6% → **76,4%** (+3,8 pp), recall czerniaka 0,70 → **0,84**, AUROC złośliwe 0,886 → **0,921**.

**Skąd zysk:**
- **ConvNeXt (layer decay + 384 px): run 3 vs run 2** accuracy 0,678 → 0,755 (**+7,7 pp**), balanced acc +5,8 pp, AUROC złośliwe +0,032, recall czerniaka +11 pp; wszystko istotne. Główne źródło poprawy.
- **B3 (sama rozdzielczość 384 px):** accuracy +1,0 pp, AUROC +0,005, oba **nieistotne**; przesunięty tylko punkt pracy (więcej wykrytych czerniaków i więcej fałszywych alarmów). Zgodne z literaturą: rozdzielczość daje niewiele.
- **Ensemble 4 modeli z dwóch rozdzielczości:** AUROC złośliwe 0,922 vs 0,921 [−0,003, +0,005], **brak zysku**, odrzucone.
- Recall per klasa (ensemble, run 2 → run 3): BCC +4,9 pp, keratoza +5,2 pp, czerniak +5,7 pp, znamię +1 pp, **rogowacenie −4,5 pp** (0,62; `AK→BCC` 28%), włókniak i naczyniowe bez zmian (n = 24-26).

**Ensemble czy jeden model (czysty test, 1350):** ensemble − ConvNeXt run 3 (wybrany na val): accuracy +1,0 pp [−0,5, +2,4], balanced acc +0,6 pp, AUROC złośliwe +0,0004, recall czerniaka +0,3 pp: **żadna różnica nie jest istotna**. Według reguły ustalonej przed runem 2: **jeden model (ConvNeXt-Tiny 384 px) wystarcza.** Przegląd wag na val też przesuwał się w stronę ConvNeXt (najlepsza bal acc przy wadze 0,7). Sam ConvNeXt run 3 jest przy tym istotnie lepszy od ensemble z runu 2 (accuracy +2,0 pp, AUROC +0,015, recall czerniaka +5 pp; więcej fałszywych alarmów +4,6 pp).

**Koszt na CPU (2 wątki, 384 px):** B3 200 ms, ConvNeXt 299 ms, ensemble 499 ms na zmianę (run 2 przy 224 px: ~194 ms ensemble).

**Kalibracja:** ECE 0,06 (ensemble), temperatura na val 1,34 (model teraz lekko zbyt pewny, w runie 2 0,89). Flaga niepewności 24% zdjęć, łapie 37/70 pominiętych nowotworów.

**Prognoza przed runem vs wynik:** accuracy ~76% (75-77) → **76,4%, trafiona**; balanced accuracy ~75,5% → 74,2%, lekko poniżej; AUROC ~0,92 → **0,921, trafiona**.

**Decyzja (2026-09-14):**
- run 3 jest istotnie lepszy od runu 2 i to on jest kandydatem do wdrożenia
- architektura: **na razie zostajemy przy ensemble B3 + ConvNeXt-Tiny 0,5/0,5 (384 px)**. Statystycznie pojedynczy ConvNeXt-Tiny 384 px jest równie dobry (reguła z runu 2 wskazywałaby jeden model, ~40% szybciej na CPU), ale ensemble ma nominalnie lepsze wszystkie metryki i decyzja o przejściu na jeden model jest odłożona
- **zostajemy przy ConvNeXt-Tiny, bez ConvNeXt-Small.** Rozważane: Small z wagami 384 px (szac. +1 pp, szansa na istotną poprawę ~30-40%, 2x wolniejszy, większe ryzyko przeuczenia; wymagałby layer decay 0,92 zamiast 0,85, bo ma 38 grup warstw zamiast 20). Odrzucone na rzecz danych
- **następny kierunek poprawy jakości: więcej danych** (więcej unikalnych zmian), bo diagnoza z runów 1-3 to przeuczenie na zbyt małej liczbie zmian
- nierozwiązane: więcej fałszywych alarmów `nev→mel` (21-22%) i słabe rogowacenie (AK→BCC)

- [ ] **Zabezpieczyć checkpointy runu 3** (`best_efficientnet_b3_highres_v3.pt`, `best_convnext_tiny_highres_v3.pt`) na Drive/lokalnie
- [ ] **Porównanie z produkcją przed wdrożeniem:** ten sam skrypt z `--export-dir` (folder z checkpointami runu 3), `--run2-dir` i `--production-dir`; trening pominięty, ~30 min (odbudowa danych + ewaluacja)
- [ ] Próg „zalecana konsultacja” dobrany pod czułość zamiast argmax (dane w `highres_ensemble_config.json`), żeby świadomie ustawić kompromis `nev→mel` vs `mel→nev`
- [ ] Margines wokół ramki Stage A przy przycinaniu + ocena end-to-end (patrz rekomendacje po runie 3)
- [x] **Analiza danych z ISIC Archive (2026-09-14, same metadane, bez obrazów):** pobrane przez API metadane wszystkich 124 961 zdjęć dermatoskopowych i kolekcji HAM10000, Challenge 2019/2020 Training, PAD-UFES-20. Wyniki:
  - **Mapowanie klas zweryfikowane na naszym teście:** diagnoza z Archive zmapowana na 7 klas zgadza się z naszą etykietą dla **1111/1125 zdjęć (98,8%)**; 100% dla BCC, keratozy, włókniaka, znamienia, czerniaka; rogowacenie 90/104 (14 zdjęć Archive opisuje jako „Squamous cell carcinoma, NOS”, bo `akiec` w HAM10000 obejmuje też chorobę Bowena, czyli SCC in situ). Liczby „już posiadanych” zgadzają się co do zdjęcia z ISIC 2019 (MEL 4522, BCC 3323, BKL 2624, DF 239, AK 867)
  - mapowanie (`diagnosis_3`): Nevus → znamię; Melanoma NOS / in situ / Invasive → czerniak; Basal cell carcinoma → BCC; Solar or actinic keratosis → rogowacenie; Seborrheic keratosis, Solar lentigo, Lichen planus like keratosis, Pigmented benign keratosis → keratoza; Dermatofibroma → włókniak; zmiany naczyniowe **na poziomie `diagnosis_2` = „Benign soft tissue proliferations - Vascular”** (nasze 253 zdjęcia VASC z ISIC 2019 nie mają `diagnosis_3`). Do decyzji: SCC in situ → rogowacenie (+433), Melanoma metastasis (+702, 286 zmian)
  - **nowe dane (poza tym, co mamy), unikalne zmiany; zdjęcia bez `lesion_id` liczone jako osobne zmiany, więc to górna granica:** rogowacenie +758 (×1,7), BCC +4666 (×3,5), keratoza +2967 (×2,8), włókniak +394 (×4,5), znamię +33 891 (×4,8), czerniak +3854 (×3,3), naczyniowe ~+549 zdjęć (×~3,5). Tylko CC-0/CC-BY: ×1,5 / ×1,9 / ×2,3 / ×3,6 / ×3,9 / ×2,4 / ×3,1
  - **licencje:** 89% danych, na których już trenujemy, to CC-BY-NC (HAM10000 i BCN20000), więc odrzucanie nowych danych NC nie jest spójne; dla pracy inżynierskiej (niekomercyjnej) NC jest dopuszczalne
  - główne źródła nowych zdjęć: Anonymous (15 066, CC-0, głównie MSK i ISIC 2020, wysoka rozdzielczość), Imperial College London (11 900, CC-BY, bez `lesion_id`), MILK study team (6 098, CC-BY-NC: test HAM10000 + MILK10k), Vienna ViDIR (5 466), Hospital Clínic Barcelona (4 475), MSK (3 007)
  - jakość etykiet nowych zdjęć: histopatologia 19 881, brak informacji 13 319, zgoda ekspertów na jednym zdjęciu 11 450, obserwacja bez zmian 6 127
  - **ryzyko wycieku:** 41 nowych zdjęć przedstawia zmiany z naszego testu (znane `lesion_id`, do wykluczenia); 1259 nowych zdjęć to kolejne zdjęcia zmian, które już mamy (OK dla train, wykluczyć dla val/test). Nasze zdjęcia testu nie mają `patient_id` w Archive (0/1257), a 127 z nich nie ma `lesion_id`; 13 295 nowych zdjęć bez `lesion_id` pochodzi od „Anonymous”, tego samego źródła co część testu, więc nie da się wykluczyć ukrytych zdjęć tych samych zmian. Rozwiązanie w runie 4: wynik główny na zdjęciach testu ze znanym `lesion_id` (1130 + PAD) i dodatkowo na całym teście
  - **szacunek po dołożeniu (ensemble run 3, ten sam test):** accuracy ~78,5-79% (77,5-80,5), AUROC złośliwe ~0,93; szansa na ≥80% ok. 25-30% (wszystkie licencje) / ~20% (tylko otwarte). Mnożnik zmian jest zawyżony przez zdjęcia bez `lesion_id`, a część etykiet jest słabiej potwierdzona

- [ ] **Run 4: więcej danych z ISIC Archive** przy tej samej architekturze (ensemble B3 + ConvNeXt-Tiny, 384 px, przepis z runu 3) i **tym samym teście** co runy 1-3. Stan archiwum sprawdzony przez API (2026-09-14, wszystkie typy zdjęć): czerniak 11 324 (mamy 4 570), BCC 12 449 (4 159), łagodne naskórkowe ~6 950 (keratoza, 2 865), fibro-histiocytic 1 479 (włókniak, 239), naczyniowe 864 (253). Do zrobienia w skrypcie:
  - tylko zdjęcia dermatoskopowe (archiwum ma ~400 tys. kafelków TBP z ISIC 2024, inna domena) i licencje CC-0 / CC-BY (bez CC-BY-NC)
  - mapowanie `diagnosis_1-5` na 7 klas, odrzucenie klas spoza aplikacji
  - deduplikacja po `isic_id` z tym, co już mamy (HAM10000 i ISIC 2019 są podzbiorami archiwum)
  - grupowanie po `lesion_id` / `patient_id` z archiwum, także dla zdjęć obecnego testu, tak żeby żadna nowa fotografia zmiany lub pacjenta z testu nie trafiła do train
  - najpierw policzyć realny przyrost unikalnych zmian per klasa; szacunek +30-100% zależnie od klasy, oczekiwany zysk +2-5 pp accuracy (niepewny)
  - checkpointy i `--export-dir` od razu na Drive
  - **Decyzje (2026-09-14):** (1) wszystkie licencje (CC-0, CC-BY, CC-BY-NC; praca inżynierska = użycie niekomercyjne); (2) SCC in situ **nie** dołączany do rogowacenia; (3) etykiety: brane histopatologia, konfokal, obserwacja w czasie i konsensus ekspertów; odrzucona ocena jednej osoby; „brak informacji” odrzucony tylko dla znamion (11,6 tys., prawie wszystkie Imperial College London bez `lesion_id`), zostawiony dla rzadkich klas; (4) limit 12 tys. nowych znamion, najpierw po jednym zdjęciu na zmianę
  - [x] **Manifest wyboru gotowy:** `backend/colab/build_isic_archive_manifest.py` → `backend/colab/data/isic_archive_new_images.csv.gz` (27 875 zdjęć) i `isic_archive_current_images.csv.gz` (metadane Archive dla 25 331 zdjęć ISIC 2019, do przegrupowania po `lesion_id`). Wybrane zdjęcia / unikalne zmiany: rogowacenie 1 038 / 734, BCC 5 324 / 4 664, keratoza 3 361 / 2 923, włókniak 421 / 381, znamię 12 000 / 12 000, czerniak 5 258 / 3 854, naczyniowe 473 / 413. Licencje: CC-BY-NC 12 179, CC-0 9 770, CC-BY 5 926. Potwierdzenie: histopatologia 16 372, konsensus 6 187, obserwacja 3 289, brak informacji 1 800 (tylko rzadkie klasy), konfokal 227. Adresy S3 `https://isic-archive.s3.amazonaws.com/images/<isic_id>.jpg` sprawdzone na 14 losowych zdjęciach; pliki mają 20 KB-1 MB, więc pobranie to raczej ~5-15 GB, a nie wcześniej szacowane 41 GB
  - [x] **Skrypt runu 4 gotowy (2026-09-14):** `backend/colab/train_isic_archive_ensemble_colab.py`. Przepis identyczny jak w runie 3 (jedyna zmienna: dane). Domyślnie montuje Google Drive i zapisuje wszystko do `MyDrive/dermavision_lesion_grouped/export_v4` (ostrzega, jeśli folder nie jest na Drive); pobrane zdjęcia Archive zapisuje jako `isic_archive_448.tar` na Drive. Nowe zdjęcia tylko do train; zdjęcia zmian z val/test odrzucane po `lesion_id` z Archive (asercja). Wynik główny na zdjęciach testu ze znaną tożsamością zmiany. Porównania sparowane z runem 3 (`export_v3`) i produkcją. Przetestowany lokalnie na syntetycznym „Archive” (adresy `file://`): 58/58 podłożonych zdjęć zmian z val/test odrzuconych, 0 w train, zdjęcia zmian z treningu dołączone do swoich grup, drugi przebieg odtworzył zdjęcia z tar i użył istniejących checkpointów
  - [x] **Run 4 uruchomiony (Colab L4, 2026-09-14)**, bez checkpointów runu 3 i produkcji na Drive; porównanie z runem 3 policzone lokalnie ze sparowanych `test_predictions.csv` (te same 1421 zdjęć). Pliki w `results/stage_b/2026-09-14_isic_archive_run4/` (brak jeszcze `training_archive_photos.csv`, potrzebnego do cytowań)
  - **Wyniki runu 4:**
    - dane: pobrane 27 875/27 875 zdjęć (20 min), **85 zdjęć zmian z val/test odrzuconych**, 563 dołączone do zmian z treningu; train 24 157 → 51 947 zdjęć (włókniak 189 → 609, naczyniowe 202 → 671, czerniak 3 969 → 9 194). Duplikaty: próg 21 bitów, czułość 0,35 (jak w runie 3), wykluczone 12 zdjęć testu + 20 tych samych zmian. Test zapamiętywania: żadna wykluczona grupa nie jest istotnie łatwiejsza (zdjęcia bez znanej tożsamości zmiany 0,726 vs 0,764)
    - trening (L4, 127 s/epokę): B3 najlepszy w epoce 9 (val bal acc 0,772, run 3: 0,757), **wczesne zatrzymanie w epoce 15, gdy accuracy jeszcze rosło**; ConvNeXt najlepszy w epoce 14/15 (0,785, run 3: 0,786), **wciąż rósł**
    - **ensemble run 4 vs run 3, pełny test, sparowany bootstrap: brak istotnych różnic** na żadnej kluczowej metryce: accuracy 0,761 vs 0,764 (−0,4 pp [−2,3, +1,5]), balanced accuracy 0,767 vs 0,742 (+2,5 pp [−1,2, +6,1]), AUROC złośliwe 0,927 vs 0,921 (+0,006 [−0,002, +0,015]), recall czerniaka 0,817 vs 0,837, `nev→mel` 19,2% vs 21,2%; McNemar 91 vs 96, p = 0,77. To samo na podzbiorze głównym (1220) i czystym w obu runach (1344)
    - **B3 sam: balanced accuracy +6,8 pp, istotnie** (0,752 vs 0,685); ConvNeXt sam: bez istotnych zmian
    - **zmieniony profil błędów (per klasa, McNemar):** rogowacenie **+11,2 pp (0,624 → 0,736, p < 0,001)**, BCC **−3,9 pp (0,882 → 0,842, p = 0,036)**, zmiany naczyniowe +11,5 pp (n=26, nieistotne), keratoza −3,5 pp, czerniak −2 pp (nieistotne). Model **częściej przewiduje rogowacenie** (239 predykcji vs 178 prawdziwych; w runie 3 168): keratoza→rogowacenie +34, BCC→rogowacenie +12; za to keratoza→czerniak −20 i rogowacenie→BCC −15
    - **decyzja „nowotwór złośliwy czy nie”:** accuracy 82,3% → 84,7%, istotnie (McNemar p = 0,011), ale to przesunięcie punktu pracy: czułość 0,884 → 0,854, swoistość 0,778 → 0,841. „Wymaga konsultacji”: 84,0% → 84,5%, nieistotne
    - ensemble vs najlepszy pojedynczy (ConvNeXt run 4): istotnie lepszy na AUROC złośliwe (+0,010) i czerniak (+0,009); kalibracja ECE 0,03 (run 3: 0,06)
    - **prognoza (accuracy ~78,5-79%) nietrafiona:** 76,1%
  - **Wniosek:** dodatkowe dane nie poprawiły istotnie ensemble przy przepisie z runu 3; zmieniły rozkład błędów (lepsze rogowacenie i mniej fałszywych czerniaków z keratoz, gorszy BCC i nadmiar rogowacenia). Najbardziej prawdopodobne przyczyny: (1) niedotrenowanie, bo przepis był dobrany do dwa razy mniejszego zbioru (ConvNeXt wciąż rósł, B3 zatrzymany za wcześnie); (2) różnice etykiet i domeny między źródłami (nadmiar rogowacenia). **Nie wdrażać runu 4 zamiast runu 3 na tej podstawie**; run 3 ma wyższą czułość na nowotwory
  - [x] **Sprawdzony nadmiar rogowacenia (hipoteza 2, 2026-09-15, lokalnie z predykcji i manifestu):**
    - nowe rogowacenie: 1037 zdjęć, same „Solar or actinic keratosis”, 76% histopatologia; źródła: MSK/Anonymous 398 + 63, **Barcelona 353** (nowe zdjęcia BCN spoza ISIC 2019), MILK 117, Imperial 58, Buenos Aires 46 (dotychczas: Barcelona 737, HAM 130)
    - nowa keratoza: 3344 zdjęcia, w tym **478 „Lichen planus like keratosis”, której w obecnych danych ISIC 2019 nie było** (tam: brodawka łojotokowa 1316, „pigmented benign keratosis” 1099, soczewicowate 209)
    - **gdzie rośnie keratoza → rogowacenie w teście:** brodawka łojotokowa 12 → 35, plama soczewicowata 10 → 14, „pigmented benign keratosis” 4 → 7; według źródła **Barcelona 22 → 49**, MILK 4 → 7, PAD 3 → 7. BCC z Barcelony: recall 0,870 → 0,822, w tym 21 BCC → rogowacenie. Rogowacenie z Barcelony: recall 0,447 → 0,658
    - **wniosek:** to nie konflikt etykiet obcego źródła (błędy dotyczą zwykłych brodawek łojotokowych z Barcelony, nie LPLK), tylko przesunięcie granicy decyzji rogowacenie / keratoza / BCC po dołożeniu zróżnicowanych przykładów rogowacenia. Kandydat do korekty bez treningu: przesunięcia (bias) klas dobrane na walidacji
  - [x] **Run 5 uruchomiony (Colab A100, 2026-09-19)**, wyniki i wnioski niżej; cel 80/80 nieosiągnięty (accuracy 77,2%), kandydat do wdrożenia: ConvNeXt-Small + B3
  - [x] **Run 6 uruchomiony (Colab A100, 2026-09-20)**: accuracy 77,5-77,8%, cel 80% nieosiągnięty; uśrednianie ziaren bez istotnego zysku, rozrzut ziaren 2 pp; wyniki niżej
  - [x] **Run 7 uruchomiony (Colab A100, 2026-09-20)**: głowice odrzucone przez walidację (waga 0,0), czułość czerniaka spadła istotnie, **nie wdrażać**; kandydatem zostaje para z runu 6
  - [x] **Tryb selektywny zmierzony dla pary wdrożeniowej (2026-09-21)**: `selective_mode_run6_pair_colab.py`, próg pewności z walidacji; **accuracy 0,815 i balanced accuracy 0,828 przy pokryciu 90,1%**, przy pełnym pokryciu 0,769/0,776. Wyniki niżej
  - [ ] **Zamknięcie Stage B:** wdrożyć parę ConvNeXt-Small (cn42) + B3 na VPS, zmierzyć `free -m` i `docker stats`, przełączyć frontend na build produkcyjny; w pracy raportować 76,9% accuracy przy pełnym pokryciu oraz **81,5% / 82,8% balanced przy pokryciu 90%** (tryb z odmową odpowiedzi), a obok metryki 6 klas 0,824, złośliwe czy nie 0,863, top-3 0,966
  - [x] Próg flagi niepewności ustawiony na 0,509 w `backend/.env` i w `backend/.env.example` (2026-09-22), czyli w punkcie odpowiadającym pokryciu 90% zmierzonemu na walidacji; 0,65 odpowiadało pokryciu około 75%
  - [x] Testy backendu (2026-09-22): `backend/tests/`, 13 testów endpointu `/analyze` z atrapami modeli, bez wymagania wag i PyTorcha. Pokrywają progi niepewności, degradację przy brakujących wagach, przycinanie ramki i walidację konfiguracji zestawu
  - [x] `backend/.env.example` (2026-09-22): bez niego `docker compose up` kończył się błędem po sklonowaniu repo
  - [x] README zaktualizowany do stanu po runie 8 (2026-09-22): kandydat wdrożeniowy, skuteczność z trybem selektywnym, rozbicie na zbiory źródłowe i uczciwa lista ograniczeń
  - [x] **Run 8 uruchomiony (Colab A100, 2026-09-22)**: wszystkie cztery dźwignie bez zysku, czyszczenie etykiet prawdopodobnie zaszkodziło; **zestaw trzech modeli cn8+cn42+b3 daje pierwszą istotną poprawę accuracy od runu 3** (+1,81 pp, p=0,003) bez kosztu w czułości czerniaka; **rozbicie na źródła: HAM10000 0,857, BCN20000 0,742**. Wyniki niżej
  - [ ] **Decyzja do podjęcia: czy odblokować trzeci model w zestawie.** Zestaw trzech ma accuracy 0,789 i balanced 0,791 wobec 0,771/0,779 pary z runu 6, przy czułości czerniaka nieodróżnialnej (0,873 wobec 0,877), kosztem ~825 ms na CPU zamiast 419 i około 1,5 GB RAM
  - [ ] Potwierdzić przynależność zdjęć do HAM10000 listą `image_id` z `HAM10000_metadata.csv` (dziś rozdzielone po zakresie identyfikatorów ISIC)

### Wyniki runu 6 (Colab A100, 2026-09-20): cel 80% nieosiągnięty, uśrednianie ziaren bez istotnego zysku

Pliki: `results/stage_b/2026-09-20_run6_seeds_fixres/`. Trening: ConvNeXt-Small trzy razy (ziarna 42, 1337, 2024), po ~78 s na epokę, zatrzymania w epokach 25, 19 i 28; B3 wzięty z runu 5; cztery dotrenowania w 448 px po 3 epoki.

- **Rozrzut ziaren jest duży:** najlepsze checkpointy na czystym val to 0,793/0,808 (cn42), 0,796/0,801 (cn2024) i 0,763/0,795 (cn1337, zatrzymany najwcześniej). Na teście podstawowym pojedyncze modele dają 0,772, 0,761 i 0,752 accuracy, czyli **2 pp rozrzutu z samego ziarna**. To odpowiedź na pytanie, ile w wyniku jest przypadku
- **SWA wybrane tylko dla cn1337**, dla dwóch pozostałych wygrała najlepsza epoka. Uwaga metodologiczna: to porównanie jest z definicji stronnicze wobec SWA, bo „najlepsza epoka" była wybierana pod walidację
- **FixRes w 448 px nie wygrał u żadnego modelu.** Zgodnie z przewidywaniem: zdjęcia są zapisane w 448 px, więc ewaluacja w 448 px je skaluje w górę i nie ma skąd wziąć detalu
- **Test podstawowy (n=1220), accuracy / balanced:** trzy ziarna + B3 0,778/0,781, cn42+cn1337+B3 0,778/0,782, trzy ziarna 0,775/0,777, cn42+cn2024 0,776/0,777, **cn42+B3 0,769/0,776** (czułość czerniaka 0,877, czerniak→znamię 15/260, AUROC złośliwe 0,933), cn42 sam 0,772/0,782, B3 sam 0,748/0,756, run 4 0,764/0,764
- **Uśrednianie trzech ziaren kontra jedno:** accuracy +0,25 pp (nieistotne), balanced -0,5 pp, a `nev→mel` istotnie gorsze (+3,2 pp, p=0,002). Czyli nic
- **run 7 kontra run 6 pair na pełnym teście:** AUROC złośliwe +0,005 istotnie, reszta bez różnic
- **Metryki, które przekraczają 80%** (trzy ziarna, test podstawowy): accuracy przy pokryciu 90% **0,812**, przy 80% 0,845, wersja 6-klasowa (rogowacenie scalone z keratozą) **0,824**, decyzja złośliwe czy nie 0,863, top-3 0,966
- **Różnica walidacja kontra test per klasa** (pierwszy raz mamy `val_predictions.csv`): keratoza -10,6 pp, włókniak -14,1 pp, BCC -6,4 pp, rogowacenie +2,4 pp, znamię +2,1 pp, czerniak -0,4 pp; accuracy -2,6 pp. Żeby mieć 80% na teście, trzeba mieć około 82,6% na walidacji
- **Wyciek:** wszystkie kontrole czyste

**DECYZJA (2026-09-20): maksymalnie dwa modele w zestawie.** Przy tym ograniczeniu kandydatem pozostaje **cn42 + B3**, czyli dokładnie ten sam zestaw co kandydat z runu 5 (cn42 to ten sam model, to samo ziarno i przepis). Run 6 nie zmienia więc tego, co wdrażamy; jego wartością jest pomiar rozrzutu ziaren i potwierdzenie, że uśrednianie modeli tej samej architektury jest wyczerpane.

### Run 7: głowice specjalistyczne zamiast kolejnego głosu (skrypt napisany 2026-09-20: `backend/colab/train_run7_specialist_heads_colab.py`)

**Diagnoza (policzona na predykcjach runu 6, test podstawowy, para cn42 + B3):** 655 zdjęć trafia do trójkąta rogowacenie / keratoza / BCC i **134 z nich są pomylone wewnątrz trójkąta**, czyli 11,0 pp accuracy; kolejne 58 błędów to znamię kontra czerniak, czyli 4,8 pp. Razem 15,8 pp w dwóch decyzjach. W 71% błędów w trójkącie prawdziwa klasa jest druga w kolejności, ale mediana przewagi błędnej klasy wynosi 0,501, więc model myli się pewnie. **Wniosek: głowica na zamrożonych cechach nie wystarczy, specjalista musi uczyć się własnych cech.**

**Architektura, nadal dwie sieci:**
- sieć 1: ConvNeXt-Small z runu 6 (`best_cn42_run6.pt`), reużyta bez trenowania, 7 klas
- sieć 2: EfficientNet-B3 trenowany tu wielozadaniowo, jeden backbone i trzy głowice: 7 klas (zachowuje dzisiejsze zachowanie pary i głos B3 przy czerniaku), 3 klasy trójkąta keratynocytowego (uczone w 448 px na przebudowanym zbiorze 640 px, bo o tej granicy decyduje tekstura) i 2 klasy znamię / czerniak

**Decyzja przy jednym zdjęciu:** para uśrednia rozkłady 7-klasowe jak dziś; jeśli szczyt wypada w grupie, decyzję wewnątrz grupy miesza się z odpowiednią głowicą, zachowując całą masę prawdopodobieństwa grupy. Routing się nie zmienia, więc **głowica keratynocytowa nie może dotknąć żadnej decyzji o czerniaku**. Głowica melanocytarna może, więc jej waga jest dobierana pod twardym warunkiem: czułość na czerniaka na czystym val nie może spaść poniżej pary bazowej.

**Zasada akceptacji:** każdy pokrętek (TTA z odbiciem, dwie wagi mieszania, jednoparametrowa korekta rozkładu klas) wchodzi do użycia tylko jeśli daje co najmniej `--min-val-gain` accuracy na czystym val i nie kosztuje więcej niż `--max-bal-drop` balanced accuracy. Jeśli nic nie pomaga, systemem jest niezmieniona para, więc **dolna granica to wynik runu 6**.

**Sprawdzona i odrzucona po drodze:** korekta rozkładu klas jako główny mechanizm. Zmierzona na runie 5 daje najwyżej +1,0 pp accuracy kosztem 2 pp balanced accuracy i rozbija rzadkie klasy (włókniak 0,667 → 0,542). Zostaje tylko jako opcjonalny pokrętek z jednym parametrem.

**Raport:** para z każdą głowicą osobno i z obiema, efekt routingu w sztukach (skierowane, zmienione, naprawione, zepsute), porównania sparowane z runem 6 i runem 4, metryki per klasa i kliniczne, czas i RAM na CPU oraz zwykły checkpoint 7-klasowy specjalisty (`best_b3_run7_7class.pt`), który obecny backend wczytuje bez zmian.

**Czas (A100):** przebudowa zbioru w 640 px ~10 min, specjalista ~35-45 min, strojenie i ewaluacja ~25 min, razem **~1 h 15 min**. ConvNeXt nie jest trenowany od nowa.

**Prognoza:** start 76,9% (para cn42 + B3), głowica keratynocytowa +1,0 do 2,5 pp, melanocytarna +0,5 do 1,5 pp plus czułość czerniaka, TTA i korekta rozkładu +0,3 do 1,0 pp, czyli **79 do 80,5%** i **około 45% szans na przekroczenie 80%**. Przedział ufności pomiaru to ±2,3 pp, więc nawet trafione 80% będzie statystycznie nieodróżnialne od 77%.

**Nieujęte celowo:** dedykowany specjalista jako trzecia sieć (wyższy sufit, ale łamie ograniczenie dwóch modeli) i ponowne pobranie archiwum ISIC w wyższej rozdzielczości (zdjęcia z archiwum są ograniczone do 448 px, więc przebudowa 640 px pomaga tylko zdjęciom z HAM10000, ISIC 2019 i PAD).


### WYNIKI runu 8 (Colab A100, 2026-09-22): cztery dźwignie bez zysku, ale zestaw trzech modeli wreszcie istotnie lepszy

Pliki: `results/stage_b/2026-09-22_run8_longer_highres/`, w tym `analiza_offline.md` z poprawkami policzonymi lokalnie. Test podstawowy ma tu **n=1217**, a nie 1220: kontrola wycieku przeliczona na zbiorze 640 px znalazła 13 duplikatów zamiast 12 i 62 pacjentów PAD zamiast 60.

**Prognoza przed runem: 78-81% accuracy, 50-55% szans na 80%. NIETRAFIONA** - para runu 8 dała 0,7683, a po naprawieniu błędu ze skryptu 0,7781.

- **Błąd w skrypcie:** modele runu 6 dostały kopię zbioru w 448 px, a B3 w parze runu 8 ten sam zbiór 640 px. Ten sam checkpoint traci **1,3 pp accuracy i 3,1 pp czułości czerniaka wyłącznie przez rozdzielczość zapisu zdjęć**. To osobny wynik wart odnotowania w pracy
- **Żadna z czterech dźwigni nie zadziałała.** Dłuższy trening: najlepsza epoka i tak wypadła na 9. Zbiór 640 px: bez zysku. Wykładnik losowania z cRT: +1,1 pp na walidacji i wszystko stracone na teście (luka -3,3 pp, największa w projekcie), do tego ECE 0,113. Czyszczenie etykiet: **prawdopodobnie zaszkodziło**, bo odrzuciło 213 czerniaków, a `mel→nev` wzrósł o 4,6 pp przy p<0,001
- **Wniosek metodologiczny:** czyszczenie etykiet metodą „model pewnie mówi co innego" nie odróżnia błędnej etykiety od trudnego, ale poprawnego przypadku. W czerniaku usuwa dokładnie te przykłady, na których trzeba się nauczyć
- **`cn8` sam jest gorszy od `cn42` sam** (0,7666 wobec 0,7732). Run 8 nie zrobił lepszego modelu, tylko inny; jego wartość to różnorodność błędów
- **Zestaw trzech modeli cn8+cn42+b3: 0,7888 / 0,7905, czułość czerniaka 0,8731.** Wobec pary z runu 6 accuracy **+1,81 pp (p=0,003)** i balanced **+1,20 pp (p=0,012)**, przy czułości czerniaka nieodróżnialnej (-0,38 pp, p=0,895). **Pierwsza istotna poprawa accuracy od runu 3.** Zestawianie nasyca się na trzech: cztery i pięć modeli są gorsze
- **Tryb selektywny, trzy modele:** 0,8233 accuracy i 0,8314 balanced przy pokryciu 91,6%
- **Rozbicie na zbiory źródłowe (zestaw trzech modeli):** HAM10000 n=384 **accuracy 0,8568, balanced 0,8500**; ISIC 2019 / BCN20000 n=731 0,7415 / 0,7123; PAD-UFES-20 n=102 0,8725 / 0,7746. **To wyjaśnia wszystkie liczby projektu:** na dystrybucji HAM10000, tej samej, na której zwycięzca ISIC 2018 ma 0,885 balanced, ten system ma 0,850, bez metadanych i na podziale grupowanym po zmianach. Spadek wyniku łącznego bierze się z BCN20000, czyli zdjęć „in the wild"

### Run 8: dłuższy trening, prawdziwe 640 px, rozkład losowania i czyszczenie etykiet (skrypt napisany 2026-09-21)

Pełny przegląd literatury z cytatami: `RESEARCH.md`. Ten run nie zmienia architektury, tylko naprawia cztery rzeczy w przepisie.

**Diagnoza policzona na `run6_ensemble_summary.json`, nie z literatury:**

- **Model jest niedotrenowany.** Zbiór treningowy ma 51 947 zdjęć, `samples_per_epoch` = 14 000, najlepsze epoki 16 / 10 / 20. Przy najlepszym checkpoincie model zobaczył 238 000 / 154 000 / 294 000 próbek, czyli **4,6 / 3,0 / 5,7 przejścia przez zbiór**. Zwycięzca SIIM-ISIC 2020 trenował każdy model na ~500 tys. próbek
- Przy `class_balance_power = 1.0` każda klasa dostaje 2000 losowań na epokę niezależnie od liczności. Dla znamion (24 502 zdjęcia) to 8% klasy na epokę, więc przez 17 epok **około 25% zdjęć znamion nie zostaje pokazanych ani razu**, a włókniak dostaje ponad 50 powtórzeń każdego zdjęcia
- **Skutek: wniosek runu 4 („więcej danych nie pomaga") jest przedwczesny.** Budżet 14 000 próbek na epokę się nie zmienił, więc dołożone 27 790 zdjęć nie dołożyło ani jednej próbki obliczeń. Nie przetestowano hipotezy „więcej danych", tylko „te same obliczenia rozłożone na większą pulę"
- **`class_balance_power` było zaszyte na stałe** w `SHARED_RECIPE` i nie miało flagi; przez sześć runów nigdy nie ruszone. Literatura (Kang i in., arXiv:1910.09217) wskazuje pełne zbalansowanie jako najgorsze dla ogólnego accuracy i przeuczające na klasach rzadkich. Nasze liczby to potwierdzają: balanced accuracy 0,7765 jest **wyższe** niż accuracy 0,7689
- **Zapis w 448 px pomniejsza HAM10000**, które ma natywnie 600x450. FixRes w runie 6 nie miał szans, bo detal został wyrzucony przy budowaniu zbioru. Przebudowa do 640 px zajęła w runie 7 **47 sekund**
- Czyszczenie etykiet ma poparcie w literaturze o jakości tych zbiorów (Cassidy i in. 2022: 14 310 duplikatów; audyt Nature Scientific Data 2025: duplikaty, wyciek, błędne etykiety)

**Cztery dźwignie runu 8:**

| Dźwignia | Zmiana wobec runu 6 | Oczekiwany zysk |
|---|---|---|
| Dłuższy trening | `samples_per_epoch` 14k → 28k, epok 28 → 45, patience 9 → 12 | +1 do 2,5 pp |
| Prawdziwe 640 px | `--resize-to` 448 → 640, trening w 448 px zamiast 384 | +0,5 do 2 pp |
| Rozkład losowania | `--class-balance-power` 1,0 → 0,7, plus cRT z wyborem wykładnika na walidacji | +0,5 do 1,5 pp |
| Czyszczenie etykiet | odrzucenie ~3% treningu na podstawie predykcji out-of-fold | +1 do 2 pp |

**Architektura bez zmian: nadal dwie sieci.** Nowy ConvNeXt-Small (`cn8`) plus B3 z runu 5/6 bez trenowania (chyba że `--retrain-b3`).

**cRT (faza 3):** po treningu backbone jest zamrażany, cechy liczone raz, a sama warstwa liniowa uczona pod wykładniki 0,0 / 0,3 / 0,5 / 0,7 / 1,0. Wybór na czystej walidacji z regułą akceptacji: accuracy musi wzrosnąć o `--min-val-gain`, a balanced accuracy i czułość czerniaka nie mogą spaść więcej niż o `--max-bal-drop` (1,5 pp) i `--max-melanoma-drop` (1 pp). Gdy nic nie przejdzie, zostaje głowica z treningu, więc **dolna granica to wynik samego treningu**.

**Czego run 8 nie robi, celowo:** nie zmienia architektury (run 5 pokazał, że to nie jest wąskie gardło), nie dokłada metadanych pacjenta (poza zakresem pracy) i nie używa modeli fundamentowych na licencjach niekomercyjnych.

**Nowe w raporcie wobec runu 6:** krzywa pokrycie-trafność z progiem z walidacji, **rozbicie wyników na zbiory źródłowe** (HAM10000 / ISIC 2019 / PAD-UFES-20) oraz pełne wektory siedmiu prawdopodobieństw dla **każdego** wariantu w plikach CSV, żeby analizy pewności nie wymagały ponownej inferencji.

**Uczciwość porównania:** modele runu 6 są oceniane na kopii val/test zapisanej w 448 px, czyli w rozdzielczości, w której były uczone. Ocenianie ich na zbiorze 640 px byłoby przesunięciem dystrybucji na ich niekorzyść, czyli wygodnym dla runu 8.

**Czas na A100:** zbiór 640 px ~8 min, czyszczenie ~35 min, trening ~2,5-3 h, cRT ~10 min, ewaluacja ~25 min, razem **około 4 godzin**.

**Prognoza przed runem:** accuracy **78 do 81%** na teście podstawowym, **szansa na przekroczenie 80%: 50-55%**. To ósme podejście do tego samego zbioru testowego, więc niezależnie od wyniku do pracy idzie formuła „X% przy przedziale ufności ±2,3 pp, po ośmiu eksperymentach na tym samym zbiorze testowym".

**Uwaga konstrukcyjna:** w odróżnieniu od runów 1-7 ten skrypt nie powiela kodu budowania zbioru, kontroli wycieku i ewaluacji, tylko importuje `train_run6_seeds_fixres_colab.py` jako moduł. Powód: ta część ma być identyczna co do bitu, żeby porównania były sparowane, a przepisywanie 1500 linii to wyłącznie okazja do pomyłki.

### Tryb selektywny pary wdrożeniowej (2026-09-21): pierwszy wynik powyżej 80% na obu metrykach naraz

Pliki: `results/stage_b/2026-09-21_selective_mode_run6_pair/`. Skrypt: `backend/colab/selective_mode_run6_pair_colab.py` (nic nie trenuje, ~4 min na A100 plus odtworzenie zdjęć). Para ConvNeXt-Small (`best_cn42_run6.pt`) + EfficientNet-B3 (`best_b3_run6.pt`), wagi 0,5/0,5, czyli dokładnie kandydat wdrożeniowy.

**Metoda:** pewność = największe z siedmiu prawdopodobieństw uśrednionej pary. Próg wyznaczany jako kwantyl pewności na **czystej walidacji** (n=1336) i stosowany na teście podstawowym (n=1220) bez zmian, więc pokrycie na teście wychodzi inne niż zadane. Dobranie progu wprost na teście byłoby strojeniem na teście.

**Walidacja pomiaru:** przy pełnym pokryciu skrypt odtworzył accuracy 0,76885 i balanced 0,77645, czyli **co do cyfry** wyniki runu 6 dla tej pary. Potwierdza to, że odtworzone z Kaggle zdjęcia val/test to te same zdjęcia co w runie 6 (zdjęcia z archiwum ISIC trafiały wyłącznie do treningu, więc nie są do tego potrzebne).

| Cel pokrycia | Próg z walidacji | Pokrycie na teście | Accuracy | Balanced |
|---|---|---|---|---|
| 100% | - | 100% | 0,7689 | 0,7765 |
| 95% | 0,4749 | 93,4% | 0,8009 | 0,8206 |
| **90%** | **0,5091** | **90,1%** | **0,8153** | **0,8283** |
| 85% | 0,5528 | 85,8% | 0,8271 | 0,8355 |
| 80% | 0,6051 | 80,8% | 0,8438 | 0,8464 |
| 70% | 0,7112 | 69,8% | 0,8779 | 0,8767 |

- **Balanced accuracy rośnie szybciej niż accuracy** (+5,2 pp wobec +4,6 pp przy pokryciu 90%), czyli odrzucane są głównie przypadki z klas trudnych, a nie losowe. Para wypada tu lepiej niż zestaw trzech ziaren zmierzony na tych samych zasadach (0,8151 / 0,8106 przy pokryciu 89,1%): ta sama accuracy, ale **balanced wyżej o 1,8 pp**
- **Bezpieczeństwo, przy pokryciu 90%:** czerniaków rozpoznanych błędnie mimo wydania odpowiedzi **25 zamiast 32**, a 15 czerniaków trafia do oceny lekarskiej; nowotworów złośliwych uznanych za łagodne **45 zamiast 66**. Czułość czerniaka wśród zdjęć, na które model odpowiada, rośnie z 0,877 do **0,898**. Czyli tryb selektywny nie chowa błędów, tylko część z nich zamienia na skierowanie
- **Skład odrzuconych (121 zdjęć):** keratoza 35/235, znamię 30/249, BCC 20/283, czerniak 15/260, rogowacenie 14/143, włókniak 7/24, naczyniowe 0/26. Rozkład zgodny z profilem błędów modelu
- **Punkt pracy backendu:** dziś `DERMAVISION_CLASSIFICATION_THRESHOLD=0.65` odpowiada pokryciu około 75%, czyli ostrzej niż zmierzone 90%. Żeby wdrożenie pracowało w raportowanym punkcie, próg powinien wynosić **0,509**

**Formuła do pracy (obie liczby zawsze razem):** „Przy pokryciu 90% dokładność na przypadkach rozstrzyganych automatycznie wynosi 81,5%, a zrównoważona 82,8%, wobec 76,9% i 77,6% przy pełnym pokryciu. Próg pewności wyznaczono na zbiorze walidacyjnym." Samo „81,5%" bez pokrycia jest nieuczciwe.

**WYNIKI runu 7 (Colab A100, 2026-09-20): głowice specjalistyczne odrzucone przez walidację, run 7 nie jest wdrożeniowy.**

Trening: B3 wielozadaniowy, 25 epok po ~158 s (pierwsza 545 s), bez wczesnego zatrzymania, score na czystym val rósł do końca (0,8183). Głowice na walidacji: trójkąt 0,80-0,83 balanced, znamię / czerniak 0,84. Zbiór 640 px zbudowany w 47 s (16 971 zdjęć treningowych trójkąta).

- **Obie wagi mieszania wyszły 0,0, czyli głowice nie weszły do użycia.** Siatka dla trójkąta spada monotonicznie (0,0: 0,8099; 0,2: 0,8084; 0,5: 0,8001; 0,7: 0,7987), czyli **rozkład warunkowy pary wewnątrz trójkąta jest lepszy niż dedykowana głowica**. Dla znamię / czerniak waga 0,1 dała +0,15 pp, poniżej progu akceptacji 0,3 pp. Korekta rozkładu klas też odrzucona (tau 0,25 dawało +0,3 pp accuracy kosztem 0,4 pp balanced, poniżej reguły). TTA z odbiciem przyjęte (+0,37 pp na val)
- **Powód porażki: głowice siedzą na słabszym modelu.** B3 wielozadaniowy sam daje 0,736 accuracy na teście podstawowym, a ConvNeXt-Small 0,772, więc specjalista uczony na cechach B3 nie ma jak pobić uśrednionej decyzji pary. Do tego **wielozadaniowość pogorszyła samego B3**: czułość czerniaka 0,731 wobec 0,862 dla B3 z runu 6, accuracy 0,736 wobec 0,748
- **Skutek dla pary:** run 7 (cn42 + B3 wielozadaniowy, z TTA) ma na teście podstawowym accuracy 0,772 i balanced 0,777, czyli tyle samo co para z runu 6 (0,769/0,776, różnica nieistotna), ale **czułość czerniaka spadła istotnie: 0,831 wobec 0,877 (p=0,004)**, czerniak→znamię 22 wobec 15 (p=0,036), AUROC złośliwe 0,928 wobec 0,933 (p=0,030). Na pełnym teście to samo
- **Wniosek: nie wdrażać runu 7.** Kandydatem pozostaje para z runu 6, czyli ConvNeXt-Small (cn42) + B3 z runu 5/6, bez zmian
- **Zafałszowany alarm w kontroli zapamiętywania:** zdjęcia wykluczone jako `pad_patient_in_train` mają accuracy 0,898 przy 0,772 na podzbiorze podstawowym (p=0,012). To artefakt modalności, nie wyciek: PAD-UFES-20 to zdjęcia telefonem, a cały podzbiór telefonowy ma accuracy 0,843 wobec 0,766 dla dermoskopii. Do poprawy w przyszłych skryptach: porównywać w obrębie tej samej modalności
- **Koszt na CPU (2 wątki, 384 px):** ConvNeXt-Small 295 ms, B3 126 ms, para 421 ms; z drugim przejściem specjalisty w 448 px 592 ms. RSS świeżego procesu z obiema sieciami 1090 MB po wczytaniu, szczyt 1143 MB (Colab z torchem CUDA, na CPU-owym VPS będzie o kilkaset MB mniej)

**Co z tego wynika dla ewentualnego runu 8 (nieplanowany):** żeby głowica specjalistyczna miała sens, musiałaby siedzieć na ConvNeXt-Small, a nie na B3, i nie powinna psuć głowicy 7-klasowej (mniejsze lambdy albo trening dwuetapowy z zamrożonym backbonem i odmrożonym ostatnim blokiem). Druga opcja, tania: mieszanie warunkowe tylko wtedy, gdy para jest niepewna wewnątrz grupy (bramka na marginesie), zamiast mieszania na wszystkich skierowanych zdjęciach. Obie do policzenia bez ponownego treningu, bo logity są w `export_v7/logits_cache`.

### Run 5 „na maksa”: ConvNeXt-Small + EfficientNetV2-M (+ B3), plan zaakceptowany 2026-09-15, skrypt napisany 2026-09-16 (`backend/colab/train_run5_max_ensemble_colab.py`)

**Decyzja:** cel accuracy i balanced accuracy ≥80%; zgoda na kilka zmian naraz (kosztem rozdzielenia przyczyn w analizie), budżet A100 ~4-5 h i ~1 s na zmianę na CPU; **384 px** (nie 448); ConvNeXt-Tiny zastąpiony **ConvNeXt-Small** (zmiana wcześniejszej decyzji o pozostaniu przy Tiny).

**Dlaczego nie para z B3 (pomiar na runie 4, pełny test):** B3 prawie nie poprawia accuracy ensemble (naprawia 49 błędów ConvNeXt, psuje 44 jego trafienia, netto +0,4 pp), bo jest słabszy (73,1% vs 75,7%) i mało różny (korelacja błędów 0,63, kappa 0,79, sufit „oracle” pary 81,6%). Realnie wnosi tylko lepsze szeregowanie ryzyka: AUROC złośliwe 0,918 → 0,927 i czerniak 0,937 → 0,946 (oba istotne) oraz przewagę na rzadkich klasach (rogowacenie 73,6 vs 69,7%, naczyniowe 96,2 vs 88,5%). Do celu 80% accuracy potrzebny jest mocniejszy i bardziej różny partner.

**Skład (timm, otwarte licencje):**
| model | parametry | CPU 384 px, 2 wątki (PC dewelopera) | wagi startowe | rola |
|---|---|---|---|---|
| ConvNeXt-Small | 49,5 mln | ~400 ms | `convnext_small.in12k_ft_in1k` | główny model, najlepsza rodzina w runach 3-4 |
| EfficientNetV2-M | 52,9 mln | ~500 ms | `tf_efficientnetv2_m.in21k_ft_in1k` (pretrening w 384 px) | mocny partner z innej rodziny |
| EfficientNet-B3 | 10,7 mln | ~130 ms | jak dotąd | opcjonalny trzeci głos (AUROC, rzadkie klasy) |

**Co robi skrypt (zmiany względem runu 4):**
1. dane i val/test identyczne jak w runie 4 (zdjęcia z `isic_archive_448.tar` na Drive, manifest, te same wykluczenia)
2. trening wszystkich trzech modeli w 384 px, dłużej: ~25-30 epok, patience 8-10, cosine rozciągnięty; ConvNeXt-Small z layer decay przeliczonym na jego 38 grup warstw (0,92, najniższy mnożnik lr ~0,046, jak w Tiny); przepis i augmentacje jak w runach 3-4
3. dwa checkpointy z każdego modelu (najlepszy po val balanced accuracy i ostatnia epoka)
4. **wszystkie 7 kombinacji trzech nowych modeli** (3 pojedyncze, 3 pary: ConvNeXt-S + V2-M, ConvNeXt-S + B3, V2-M + B3, oraz trójka). Kolejność wyboru, wyłącznie na czystym val: (a) checkpoint każdego modelu (najlepszy vs ostatnia epoka), (b) ranking 7 kombinacji z równymi wagami, (c) tylko dla zwycięskiej kombinacji wagi ensemble i korekta granic klas (przesunięcia logitów pod balanced accuracy, z regularyzacją). Na teście raportowane wszystkie kombinacje ze sparowanym porównaniem z runami 3 i 4 oraz czasem i pamięcią na CPU każdej. Bez mieszania z modelami z runów 3-4 w wyborze (ryzyko dopasowania do val); ewentualnie tylko jako raport informacyjny
5. porównania sparowane z runem 4 (checkpointy na Drive) i runem 3 (lokalnie z `test_predictions.csv`), per klasa, decyzje kliniczne, pomiar pamięci i czasu na CPU

**Czas (A100):** odtworzenie zdjęć i zbioru ~20 min, ConvNeXt-S ~40-45 min, V2-M ~50-60 min, B3 ~25 min, ewaluacja ~20-30 min; **łącznie ~2,5-3 h**.

**Skrypt (2026-09-16):** `backend/colab/train_run5_max_ensemble_colab.py`, uruchomienie na Colabie `sys.argv = ["train_run5_max_ensemble_colab.py"]; main()`. Zapisuje do `MyDrive/dermavision_lesion_grouped/export_v5`, korzysta z danych i tara runu 4 (nic nie pobiera od nowa), każdy model zapisuje dwa razy (najlepsza epoka i ostatnia), wybiera checkpoint, kombinację z 7, wagi i przesunięcia klas wyłącznie na czystym val, a na teście raportuje wszystkie 7 kombinacji z porównaniami sparowanymi z runem 4, runem 3 i produkcją oraz czasem i szczytem RAM każdej kombinacji mierzonym w osobnym, czystym procesie. Przetestowany lokalnie na danych syntetycznych (3 modele po 1 epoce): pełna ścieżka wyboru, strojenia i raportu przechodzi bez błędu.

**Prognoza przed runem:** accuracy **~78-79,5%**, balanced accuracy **~78,5-80,5%**, AUROC złośliwe **~0,935**; **szansa, że oba ≥80%: ~15-20%** (384 px, jeden seed). Szansa na istotną poprawę accuracy względem runu 3: ~45%.

**Czy to zadziała na VPS (2,25 GB RAM, sam CPU)? Pomiar RAM procesu przy inferencji w 384 px (Python + torch + timm, bez YOLO i FastAPI):**
| zestaw | RAM po wczytaniu | szczyt przy inferencji |
|---|---|---|
| sam import torch + timm | 353 MB | |
| B3 + ConvNeXt-Tiny 224 px (**obecna produkcja**) | 515 MB | 554 MB |
| B3 + ConvNeXt-Tiny 384 px (runy 3-4) | 529 MB | 629 MB |
| **ConvNeXt-S + V2-M 384 px** | 802 MB | **859 MB** |
| **ConvNeXt-S + V2-M + B3 384 px** | 873 MB | **957 MB** |

- względem obecnej produkcji to **+300-400 MB**. Do tego YOLO Stage A i FastAPI (~150-200 MB) oraz chwilowy szczyt przy starcie, gdy checkpoint i model są w pamięci jednocześnie (~+200 MB); backend ~1,1-1,4 GB
- frontend w `docker-compose.yml` działa jako `npm run dev` (serwer deweloperski Next.js, zwykle ~300-600 MB), plus system ~150-250 MB: **razem ~1,6-2,2 GB przy limicie 2,25 GB, czyli mieści się na styk**; dwa równoczesne żądania albo `docker compose build` na serwerze mogą zabraknąć pamięci
- **czas:** na PC dewelopera para ~0,9 s, trójka ~1 s na zmianę; na słabszym CPU VPS realnie ~1,5-2 s na zmianę (zdjęcie z 2 zmianami: 3-4 s)
- zabezpieczenia przed wdrożeniem: zmierzyć obecne zużycie na VPS (`docker stats --no-stream`, `free -m`); przełączyć frontend na build produkcyjny (`next build` + `next start`, zwykle ~2-3x mniej RAM niż `next dev`, ale build lepiej robić poza VPS); ustawić swap 1-2 GB jako bufor; w razie problemów para zamiast trójki albo ograniczenie `torch.set_num_threads`

### Wyniki runu 5 (Colab A100, 2026-09-19): najlepsze modele w projekcie, ale cel 80/80 nieosiągnięty

Pliki: `results/stage_b/2026-09-19_run5_ensemble_max/`. Trening: ConvNeXt-Small 25 epok (77 s/epokę, najlepsza epoka 16), EfficientNetV2-M 23 epoki (98 s, najlepsza 14), B3 20 epok (66 s, najlepsza 12); wszystkie zatrzymane wcześniej przez patience. Łącznie ~2,5 h.

- **Wybór na czystym val (n=1336):** z każdego modelu wygrał checkpoint z najlepszej epoki, nie ostatniej. Ranking 7 kombinacji: para ConvNeXt-S + V2-M 0,795/0,815, V2-M sam 0,787/0,816, ConvNeXt-S sam 0,793/0,808, trójka 0,782/0,805, B3 sam 0,742/0,781. Po dostrojeniu wag (0,35/0,65) i przesunięciu BCC o −0,3: 0,802/0,823 na val
- **Test podstawowy (n=1220), accuracy / balanced accuracy:** trójka 0,775/0,776, para ConvNeXt-S + V2-M 0,772/0,785, **ConvNeXt-Small sam 0,772/0,782**, ConvNeXt-S + B3 0,769/0,776, V2-M sam 0,739/0,729, B3 sam 0,748/0,756, wariant strojony 0,764/0,766, run 4 0,764/0,764
- **Strojenie wag i przesunięć klas na walidacji zaszkodziło:** wariant strojony wobec tej samej pary z równymi wagami ma balanced accuracy −2,0 pp (p=0,03) i AUROC złośliwe −0,004 (p<0,001). Powód: walidacja przeszacowała EfficientNetV2-M (val balanced 0,816, test 0,729) i dostał on wagę 0,65. **Wniosek na przyszłość: dobieramy tylko skład zestawu, wagi zostają równe, bez korekty granic klas na val**
- **Różnica walidacja–test jest systematyczna, nie jest błędem:** run 3 0,784 → 0,735, run 4 0,782 → 0,764, run 5 0,815 → 0,785. Składają się na nią: wybór maksimum z szumiącej krzywej (ConvNeXt-S: szczyt 0,808, średnia z 10 ostatnich epok 0,791 przy odchyleniu 0,007; V2-M 0,816 vs 0,804), wybór najlepszej z 7 kombinacji i zwykły błąd próby (przedział ufności balanced accuracy na teście ±3,1 pp, accuracy ±2,3 pp). Wartości walidacyjne nie nadają się do raportu w pracy
- **run 5 wobec runu 4: brak istotnych różnic** na żadnej metryce (porównanie dotyczyło wariantu strojonego, czyli najgorszego z runu 5). Sam ConvNeXt-Small jest realnie o ~1 pp accuracy i 1,8 pp balanced accuracy lepszy od runu 4
- **Ensemble znów się nie broni na accuracy:** para ConvNeXt-S + V2-M naprawia 28 błędów ConvNeXta i psuje 28 jego trafień (McNemar p=1,000). Sufit „oracle” trzech modeli runu 5 to 0,849, a wszystkie trzy mylą się jednocześnie na 15,1% zdjęć
- **Struktura błędów ConvNeXt-Small (278 błędów z 1220):** keratoza ↔ rogowacenie 60 (4,9 pp accuracy), rogowacenie ↔ BCC 53 (4,3 pp), znamię ↔ czerniak 57 (4,7 pp); te trzy pary to 61% wszystkich błędów. Do 80% brakuje 34 poprawnych zdjęć
- **Metryki, które już teraz przekraczają 80%** (ConvNeXt-Small, test podstawowy): accuracy przy pokryciu 90% 0,807, przy 80% 0,839, scalone rogowacenie z keratozą 0,821, decyzja złośliwe czy nie 0,863, „wymaga konsultacji” 0,857, top-3 0,966
- **Wyciek:** wszystkie kontrole czyste, żadna wykluczona grupa nie jest łatwiejsza od podstawowej (duplikaty 0,417 przy 0,764 podstawowego, zdjęcia bez znanej tożsamości zmiany 0,758)
- **Pomiar RAM z Colaba (1,1-1,45 GB) jest zawyżony**, bo tam torch jest zbudowany z CUDA. Wiążące są pomiary lokalne na CPU: para ~859 MB, trójka ~957 MB, pojedynczy model ~700 MB

**DECYZJA (2026-09-19): wdrożeniowym kandydatem jest ensemble ConvNeXt-Small + EfficientNet-B3, ze względu na bezpieczeństwo pacjenta.** Zmierzone na teście podstawowym wobec samego ConvNeXt-Small: czułość czerniaka 0,877 vs 0,846 (+3,1 pp, istotne), czerniaków nietrafionych 32 vs 40, czerniak wzięty za znamię 15 vs 20, AUROC złośliwe 0,933 vs 0,928, kosztem 6 fałszywych alarmów znamię→czerniak więcej (43 vs 37) i czasu CPU 419 ms vs 291 ms. Accuracy bez zmian (0,769 vs 0,772, nieistotne). EfficientNetV2-M odpada: najsłabszy pojedynczy model na teście mimo najlepszego wyniku na val.

### Run 6: wycisnąć 80% accuracy (plan zaakceptowany 2026-09-19, skrypt napisany 2026-09-20: `backend/colab/train_run6_seeds_fixres_colab.py`)

**Cel:** accuracy ≥80% na teście podstawowym przy zachowaniu ensemble z B3 dla czułości na czerniaka. Dane i podział bez zmian (te same co w runach 4-5), więc różnica pochodzi wyłącznie z procedury treningu.

**Co się zmienia względem runu 5, w kolejności pewności zysku:**
1. **Trzy ziarna losowe ConvNeXt-Small** (42, 1337, 2024) i uśrednienie prawdopodobieństw. Najpewniejszy znany zysk, zwykle +1 do 1,5 pp accuracy, przy okazji usuwa loterię „która epoka wypadła najlepiej”
2. **Uśrednianie wag z ostatnich epok (SWA) zamiast wybierania najlepszej epoki.** Usuwa 1,5-2 pp optymizmu walidacji zmierzonego w runie 5; na teście zwykle +0,5-1 pp. Zapisujemy trzy checkpointy z modelu: najlepsza epoka, ostatnia, średnia z ostatnich 5
3. **Dotrenowanie 2-3 epok w 448 px i ewaluacja w 448 px** (FixRes). Zwykle +0,5-1 pp; raportujemy oba warianty rozdzielczości
4. **Bez strojenia wag i przesunięć klas na walidacji** (run 5 pokazał stratę 2 pp). Na val wybieramy tylko: checkpoint, rozdzielczość ewaluacji i skład zestawu, zawsze z równymi wagami
5. **Opcjonalnie, jeśli zostanie czas: druga głowa na trójkę rogowacenie / keratoza / BCC**, uczona tylko na tych klasach i wywoływana, gdy model główny wskaże którąś z nich. Tam leży 113 z 278 błędów, więc nawet częściowa poprawa to +1-2 pp
6. **B3:** trenowany raz, tym samym przepisem co w runie 5 (albo wczytany z `export_v5`), wchodzi do zestawu jako drugi głos
7. **Skrypt zapisuje `val_predictions.csv`**, czego zabrakło w runie 5, żeby dało się porównać odzysk per klasa między walidacją a testem

**Ewaluacja:** ten sam protokół co w runie 5 (podzbiór podstawowy, czysty i pełny, porównania sparowane z runem 5 i runem 4, metryki kliniczne, czas i RAM na CPU) plus zestawienie: pojedyncze ziarno, średnia trzech ziaren, średnia trzech ziaren + B3, każde w 384 i 448 px.

**Czas (A100):** ConvNeXt-Small 3 × ~45 min, dotrenowanie w 448 px 3 × ~10 min, B3 ~25 min (albo 0, jeśli wczytany), ewaluacja ~30 min; **łącznie ~3,5-4 h**.

**Skrypt (2026-09-20):** `backend/colab/train_run6_seeds_fixres_colab.py`, uruchomienie na Colabie `sys.argv = ["train_run6_seeds_fixres_colab.py"]; main()`. Zapisuje do `export_v6`, korzysta z danych runu 4, B3 kopiuje z `export_v5` (albo `--retrain-b3`). Z każdego modelu trzy checkpointy (najlepsza epoka, ostatnia, średnia SWA z ostatniej części harmonogramu, ze statystykami BatchNorm przeliczonymi na nowo), potem opcjonalne dotrenowanie w 448 px. Wybór wyłącznie na czystym val i wyłącznie równe wagi; na teście 15 kombinacji plus porównania sparowane z kandydatem z runu 5, pojedynczym modelem z runu 5 i runem 4. Zapisuje też `val_predictions.csv`. Przetestowany lokalnie: ziarna, SWA z BatchNorm, FixRes, wznawianie po przerwaniu (SWA obejmuje epoki sprzed i po przerwie), tryb częściowy `--models`.

**Prognoza:** accuracy **78,5-80,5%**, balanced accuracy **79-81%**; **szansa na accuracy ≥80%: 35-40%**. Uczciwe zastrzeżenie: przedział ufności samego pomiaru to ±2,3 pp, więc 77,2% i 80% to przy tej wielkości testu statystycznie ten sam wynik. Jeśli run 6 nie dowiezie 80%, w pracy raportujemy 77-79% accuracy plus metryki, które próg 80% przekraczają (pokrycie 90%, decyzja złośliwe czy nie, top-3).


### Run 5: pierwotny plan (2026-09-15, zastąpiony wersją „na maksa” wyżej)

**Cel:** sprawdzić hipotezę niedotrenowania z runu 4 (ConvNeXt wciąż rósł w epoce 14/15, B3 zatrzymany w epoce 15 przy rosnącym accuracy) i skorygować nadmiar rogowacenia, bez nowych danych i bez zmiany architektury.

**Co się zmienia względem runu 4 (celowo tylko długość treningu; reszta to ewaluacja):**
1. **Trening dłuższy, cosine rozciągnięty na więcej epok:** B3 30 epok (patience 10, było 20/6), ConvNeXt 25 epok (patience 8, było 15/6). Liczba losowań na epokę bez zmian (14 tys.), więc łącznie +50% (B3) i +67% (ConvNeXt) kroków. Learning rate, batch, augmentacje, EMA, layer decay, wagi startowe: bez zmian
2. **Dwa checkpointy z każdego treningu, bez dodatkowego kosztu:** najlepszy po val balanced accuracy (jak dotąd) i ostatnia epoka (EMA). Ewaluacja obu rozstrzyga, czy wybór po balanced accuracy zabiera modelowi accuracy (przypadek B3 w runie 4)
3. **Korekta granic klas (post-hoc, tylko na czystym val):** 7 przesunięć logitów dobranych na val pod balanced accuracy z regularyzacją (małe wartości, siatka + walidacja krzyżowa na val), raportowana jako osobny wariant `run5_ens+bias`. Wdrożenie wymagałoby dopisania przesunięć w `backend/main.py` (kilka linii), więc tylko jeśli sparowany test pokaże istotny zysk
4. **Dane:** te same co w runie 4 (zdjęcia z `isic_archive_448.tar` na Drive, manifest, identyczne val/test i wykluczenia)

**Porównania (sparowane, te same zdjęcia):** run 5 vs run 4 (checkpointy `export_v4` są na Drive), run 5 vs run 3 (lokalnie z `test_predictions.csv`), warianty checkpointów (najlepszy vs ostatni), `+bias` vs bez, ensemble vs najlepszy pojedynczy model, per klasa z McNemarem (szczególnie rogowacenie, keratoza, BCC, czerniak), czułość/swoistość decyzji „nowotwór złośliwy” i „wymaga konsultacji”.

**Czas (L4):** odtworzenie zdjęć z tar ~5-10 min, zapis zbioru ~2 min, duplikaty ~2 min, B3 do 30 × ~127 s ≈ 64 min, ConvNeXt do 25 × ~127 s ≈ 53 min, ewaluacja ~20 min. **Łącznie ~2,3-2,5 h** (mniej przy wczesnym zatrzymaniu). Na A100 ~1,3-1,5 h.

**Prognoza przed runem** (ensemble, pełny test; kalibrowana w dół, bo prognozy accuracy w runach 2 i 4 były zbyt optymistyczne, a w runie 3 trafione):

| metryka | run 3 | run 4 | **run 5 (szacunek)** |
|---|---|---|---|
| accuracy | 76,4% | 76,1% | **~77%** (76-78,5) |
| balanced accuracy | 74,2% | 76,7% | **~77,5%** (76,5-79) |
| AUROC złośliwe | 0,921 | 0,927 | **~0,93** (0,925-0,937) |
| recall czerniaka | 0,837 | 0,817 | ~0,82-0,85 |
| rogowacenie → predykcje (prawdziwych 178) | 168 | 239 | ~220-240 bez korekty, ~180-200 z `+bias` |

- szansa na istotną poprawę względem runu 3: accuracy ~25%, balanced accuracy ~55%, AUROC złośliwe ~40%; względem runu 4: accuracy ~30%, reszta ~20-30%
- korekta `+bias`: zysk accuracy 0 do +1 pp i odzyskanie części recallu BCC; ryzyko dopasowania do val (tylko ~1350 zdjęć), dlatego osobny wariant i sparowany test
- szansa na ≥80% accuracy: ~5%
- jeśli run 5 nie da istotnej poprawy: przepis jest nasycony dla tych danych i architektur; dalszy zysk wymagałby innych zmian (większy lub inny backbone, inne źródła danych, metadane, które są wykluczone), a do pracy lepiej zamknąć Stage B na runie 3 lub 4 i skupić się na ocenie end-to-end i progach klinicznych
  - [ ] ~~Uruchomić run 4 na Colabie (L4):~~ najpierw wgrać `backend/colab/data/isic_archive_new_images.csv.gz` i `isic_archive_current_images.csv.gz` do `MyDrive/dermavision_lesion_grouped/manifest/` (repozytorium jest prywatne), opcjonalnie checkpointy runu 3 do `export_v3`
  - **Plan i czas (2026-09-14):**
    1. *Decyzje przed pisaniem skryptu:* licencje (wszystkie vs CC-0/CC-BY), SCC in situ → rogowacenie (tak/nie), etykiety bez histopatologii (tak/nie), limit nowych znamion (propozycja 12 tys. zdjęć; losowanie po zmianach i tak daje każdej klasie ~1/7 losowań, a 35 tys. znamion to ~40 GB więcej do pobrania)
    2. *Manifest wyboru lokalnie* (bez Colaba, ~15 min): z pobranych metadanych plik CSV `isic_id, klasa, lesion_id, patient_id, licencja, atrybucja, URL`; Colab nie musi ponownie pobierać metadanych (API: 100 rekordów na stronę, ~30 min)
    3. *Skrypt `train_isic_archive_ensemble_colab.py`* (nowy plik): pobieranie wybranych zdjęć równolegle z S3 ISIC, zmniejszanie od razu do 448 px (oryginały nie zajmują dysku), grupowanie wszystkich zdjęć po `lesion_id` z Archive, wykluczenie z train każdej zmiany z val/test, trening B3 + ConvNeXt-Tiny 384 px przepisem z runu 3, ewaluacja i sparowane porównanie z runem 3 (join po id `test_predictions.csv`), wynik główny na zdjęciach testu ze znanym `lesion_id`; test identyczny jak w runach 1-3
    4. *Pobieranie danych na Colabie:* ~28 tys. zdjęć (z limitem znamion), szac. ~41 GB oryginałów, po zmniejszeniu ~2 GB; ~45-75 min (pobieranie + dekodowanie dużych zdjęć MSK na 2 CPU). Gotowy zbiór zapisać jako archiwum na Drive, żeby kolejne sesje go nie pobierały
    5. *Trening na T4:* B3 ~20 epok × ~340 s ≈ 1,9 h, ConvNeXt ~15-20 epok × ~350 s ≈ 1,5-1,9 h; ewaluacja ~20 min. **Łącznie ~5-6 h na T4** (w 2-3 sesjach dzięki wznawianiu) albo ~2,5-3 h na L4/A100 (Colab Pro)
    6. *Po runie:* wpis wyników do `TODO.md`, porównanie z runem 3 i z produkcją, decyzja o wdrożeniu
  - [x] Stage A: usunięte martwe pobieranie PH2 z `train_stage_a_detect_colab.py` (2026-09-22). Skrypt nigdy go nie czytał, a regulamin PH2 dopuszcza tylko badania i dydaktykę oraz zabrania redystrybucji; kopia z Kaggle jest nieoficjalna. Jedyne źródło ramek dla Stage A to teraz ISIC 2018 Task 1
- [ ] Jeśli wdrażamy wersję z TTA/temperaturą: obsługa w `backend/main.py` (wartości w `improved_ensemble_config.json`)
- [ ] Rogowacenie vs BCC na dermatoskopii (run 1: AK recall 0,40, 38/104 jako BCC): sprawdzić w wynikach runu 2, czy problem zostaje

**Następne eksperymenty (po runie 2, każdy jako osobny plik):**
- zależnie od wyników; pomysły z poprzedniej listy (TTA, pakiet przeciw przeuczeniu, losowanie po zmianach) są zawarte w runie 2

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
- Stage A (detekcja): ISIC 2018 Task 1 (segmentacja), skrypt `backend/colab/train_stage_a_detect_colab.py` (pobieranie PH2 usunięte 2026-09-22 jako martwy kod o niewygodnej licencji)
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

> **Naprawione przy przebudowie frontu 2026-09-13, potwierdzone 2026-09-22.** Warunek wyświetlania bannera to dziś samo `result.uncertain` (`frontend/components/analysis/report-step.tsx:104`), bez dawnego `!isUrgent`. Ostrzeżenie pojawia się więc także wtedy, gdy model wskazuje czerniaka albo BCC, a dodatkowo dochodzi osobne zdanie, gdy w różnicowaniu jest klasa wysokiego ryzyka.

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

**Zaobserwowane 2026-08-24 (testy poza test-splitem):** `nevus→melanoma` sprawia w praktyce wrażenie częstsze, niż liczba 35/200 z testu sugeruje — traktowane jako realny, nieodłożony problem, nie tylko artefakt jednego pomiaru.

**Hipoteza (literatura):** praca 2026 na ResNet50 (wysokoczuła detekcja czerniaka) notuje zysk czułości >4pp z dwuetapowego fine-tuningu (Faza 1: backbone zamrożony, trenuje się tylko głowica; Faza 2: cały model odmrożony, fine-tuning przy niskim LR) względem jednofazowego, na analogicznym zadaniu. Zaimplementowane jako `--freeze-epochs`/`--freeze-lr` w `train_altbackbone_cls_colab.py` (domyślnie 5 epok fazy 1 przy lr=1e-3, potem faza 2 identyczna jak dotychczasowy jednofazowy przepis — imgsz=224, surowe wagi klas, warmup+lr=1e-4).

Wynik w `results/stage_b/2026-08_original_split_single_models/best_convnext_tiny_freeze.json`:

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

Po odrzuceniu dwuetapowego fine-tuningu (wyżej) i segmentacji (za duży zakres na teraz) we własnym prywatnym teście ensemble B3+B5 sprawdzał się najlepiej praktycznie — warto więc sprawdzić ensemble złożony z **różnych rodzin architektur** (B3=EfficientNet, ConvNeXt-Tiny), nie tylko różnych rozmiarów tej samej rodziny jak dotychczasowy B3+B5. Zmierzone nowym, samodzielnym skryptem `backend/colab/ensemble_crossarch_colab.py` (uogólniona wersja `calibrate_ensemble_efficientnet_colab.py`, działa dla dowolnej pary checkpointów `timm`, nie tylko B3/B5) — tylko pomiar, bez treningu, na tym samym splicie testowym.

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
- [x] Zweryfikować w praktyce (nie tylko na test-splicie) — sprawdzone realnym zdjęciem znamienia melanocytarnego: model dał `melanoma` jako top-1 (spodziewane, mieści się w zmierzonych 27/200 `nev→mel`), **ale poprawnie pokazał baner "niska pewność"** (próg pewności/marginesu złapał ten przypadek) — mechanizm bezpieczeństwa zadziałał zgodnie z projektem, nie pojawił się fałszywie pewny wynik
- [ ] Dalsza obserwacja w praktyce na większej liczbie zdjęć, żeby potwierdzić, że to nie odosobniony dobry przypadek

### Stage A nie wykrywa `vascular_lesion` (próba naprawy wycofana, temat wstrzymany)

**Zaobserwowane 2026-08-25:** dla zdjęć zmian naczyniowych Stage A (detektor) często **w ogóle nie rysuje ramki** — zdjęcie nigdy nie trafia do klasyfikatora, niezależnie od tego, jaki mamy ensemble w Stage B. To osobny problem od wszystkiego, czym zajmowaliśmy się dotąd w tej sesji (Stage B/klasyfikacja) — dotyczy wcześniejszego etapu pipeline'u.

**Zdiagnozowana przyczyna (sprawdzone w kodzie):** `train_stage_a_detect_colab.py` trenuje detektor wyłącznie na ISIC 2018 Task 1 (maski segmentacyjne → boxy), gdzie zmiany naczyniowe są rzadkie/nieobecne — ISIC Archive historycznie zdominowany przez zmiany barwnikowe. Detektor prawdopodobnie nigdy nie widział wystarczająco przykładów tego wzorca wizualnego (rozlana czerwień, brak wyraźnej pigmentowanej granicy), więc nie rozpoznaje go jako "zmiana do zaznaczenia" (albo daje pewność poniżej `DERMAVISION_DETECTION_THRESHOLD=0,45`). Przy okazji znaleziony martwy kod: skrypt **pobiera** PH2 (`ensure_raw_datasets()`), ale nigdy go nie używa do budowy datasetu (`bootstrap_dataset()` wywołuje tylko `build_from_isic()`, nie ma `build_from_ph2()`) — nieistotne dla tego konkretnego problemu (PH2 to same zmiany melanocytarne, brak naczyniowych), ale warto odnotować jako osobną, mniejszą sprawę do ewentualnego posprzątania.

**Plan naprawy — zaimplementowane, jeszcze NIE uruchomione na Colabie:** nowy plik `backend/colab/train_stage_a_detect_vasc_colab.py` (osobny od `train_stage_a_detect_colab.py`, zgodnie z zasadą "nowy plik na nowy eksperyment" — patrz [[feedback-ml-experimentation-workflow]]). Dorzuca do treningu Stage A zdjęcia `vascular_lesion` z HAM10000 (`dx=="vasc"`) i ISIC 2019 (kolumna `VASC` jako top-score, logika parsowania metadanych skopiowana z `train_efficientnet_cls_colab.py`), z przybliżonym, heurystycznym boxem (wyśrodkowany, `WEAK_BOX_FRAC=0.85` ramki) zamiast prawdziwej maski segmentacyjnej — uzasadnione tym, że zdjęcia dermoskopowe są z założenia wykadrowane na środek zmiany. Świadomie tylko do splitu **train** (`add_vascular_lesions()` nigdy nie dotyka val/test), żeby nie zanieczyszczać metryki walidacyjnej przybliżonymi/niepewnymi etykietami. Pliki prefiksowane `vasc_<source>_...` żeby uniknąć kolizji nazw z ISIC 2018. Reszta pipeline'u (ISIC 2018 Task 1 + healthy negatives, hiperparametry) bez zmian względem oryginalnego skryptu. Bazowy checkpoint zmieniony z YOLOv8n na **YOLO26n** — świadoma decyzja, miesza dwie zmienne naraz (nowe dane + nowsza architektura), więc porównanie z produkcją nie odizoluje, co konkretnie odpowiada za ewentualną poprawę.

**Status 2026-08-29:** trening na Colabie ukończony (80/80 epok). Val (ISIC 2018, zero zdjęć naczyniowych — nic nie mówi o skuteczności na `vascular_lesion`): precision 0,928, recall 0,938, mAP50 0,964 — brak regresji na zwykłych zmianach. Skrypt wywrócił się z braku RAM na Colabie podczas końcowej wizualizacji predykcji na test-splicie (obrazek 229/260), ale to nastąpiło **po** eksporcie wag — `best_vasc.pt` zapisany poprawnie. Plik ściągnięty, leży w `models/archive/best_vasc.pt` (5,39 MB — celowo NIE w `backend/`, nie nadpisuje produkcyjnego `backend/best.pt`, 6,25 MB).

**Wdrożenie na VPS testowym i rollback (2026-08-29):** `best_vasc.pt` wgrany na VPS (`julia130.mikrus.xyz`, `~/DermaFoto/backend/`), `DERMAVISION_DETECTION_MODEL_PATH` przełączony, `docker compose up -d --build backend`. W praktyce model zaczął "przekręcać" wyniki dla innych (niekoniecznie naczyniowych) zmian — podejrzenie: sztywny, wyśrodkowany box (`WEAK_BOX_FRAC=0,85`), identyczny dla każdego dodanego zdjęcia `vascular_lesion`, mógł nauczyć detektor ogólnego uprzedzenia w stronę dużych/wyśrodkowanych ramek, co pogarsza jakość crop'a trafiającego do Stage B nawet dla zmian niezwiązanych z naczyniowymi — czego mAP50 na val (ISIC 2018) by nie złapał, bo toleruje niedokładność ramki przy IoU≥0,5. Hipoteza NIE zweryfikowana empirycznie (brak dalszej diagnostyki), tylko zaproponowana. **Rollback wykonany** — VPS z powrotem na produkcyjnym `best.pt`, potwierdzone, że znowu działa poprawnie.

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
- **Skala wycieku potwierdzona i większa niż w cytowanym audycie** — u nas (HAM10000+ISIC2019+PAD-UFES-20 łącznie) 48,8%–82,4% obrazków w każdej klasie należy do zmiany mającej >1 zdjęcie w zbiorze (np. melanoma 82,4%, basal_cell_carcinoma 79,8%, melanocytic_nevus 48,8%). Pełne statystyki per klasa (`n_groups`, `n_multi_image_groups`, `max_group_size`) w `results/stage_b/2026-08-29_lesion_audit_FLAWED/manifest.json`.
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

Uruchomienie: split `balanced_yolo_cls` odbudowany od zera z Kaggle; kontrola zgodności przeszła (accuracy 0,8424 vs 0,842), więc split i checkpointy pasują. Metadane `lesion_id` znalezione dla HAM10000, ISIC 2019 i PAD-UFES-20 (lookup 24 922 zdjęć, bez ostrzeżeń). `--lesion-safe-dir` nieużyty. Pliki: `clinical_metrics_summary.json`, `roc_malignant_by_modality.png`, `reliability_original_test.png` (`results/stage_b/2026-09-13_clinical_metrics/`).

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
- [x] Jasna, kliniczna paleta (tokeny Tailwind v4 w `app/globals.css`): ciepłe tło, tekst grafitowy, akcent petrol, kolory ryzyka zarezerwowane wyłącznie dla znaczenia klinicznego. **Zmiana 2026-09-14:** akcent petrol zastąpiony błękitem `#1e6bb8`, neutralne tło i linie przestawione na chłodne, niebieskawe odcienie, ciemne tło podglądu na granat (token `viewer`); kontrast sprawdzony pod WCAG AA
- [x] Niskie ryzyko ma celowo neutralny kolor (slate), a nie zielony ✓, żeby łagodnie wyglądający wynik AI nie był odbierany jako „wszystko w porządku”
- [x] Fonty IBM Plex Sans / Plex Mono z `latin-ext` (polskie znaki). Własny znak graficzny i favicon dodane, a potem usunięte (zostaje sama nazwa tekstowa)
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

**Poprawki 2026-09-13 (druga runda)**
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
