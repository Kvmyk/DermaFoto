# Przegląd literatury: skąd bierze się sufit skuteczności w Stage B

Zebrane 2026-09-21 na potrzeby rozdziału o ograniczeniach pracy inżynierskiej. Każda pozycja ma
pełny opis bibliograficzny, wyciągnięte liczby i notkę, jak się ma do wyników DermaFoto.

**Uwaga o wiarygodności:** liczby oznaczone **[zweryfikowane]** odczytałem z pełnego tekstu albo
ze strony publikacji. Oznaczone **[z wyszukiwarki]** pochodzą ze streszczeń wyników wyszukiwania i
przed wpisaniem do pracy trzeba je potwierdzić w źródle.

---

## 1. Wynik zależy przede wszystkim od tego, na czym się mierzy

To jest najważniejszy wniosek całego przeglądu. Te same siedem klas, ta sama dziedzina, a wyniki
rozjeżdżają się o dwadzieścia punktów, bo różnią się zbiory testowe.

| Benchmark | Klasy | Zwycięska balanced accuracy |
|---|---|---|
| ISIC 2018 Task 3 (test 1512 zdjęć, dystrybucja HAM10000) | 7 | **0,885** [z wyszukiwarki] |
| ISIC 2019 (test z klasami SCC i „unknown", dane BCN20000) | 8 + unknown | **0,636** z danymi zewnętrznymi, **0,607** bez [z wyszukiwarki] |
| ISIC 2019, podział grupowany po zmianach, tylko obraz (ISIC-ViT 2026) | 8 | **0,648** [zweryfikowane] |
| ISIC 2019, podział grupowany, obraz + metadane (ISIC-ViT 2026) | 8 | **0,754** [zweryfikowane] |
| HAM10000, podział grupowany po zmianach, EfficientNet-B0 (ham-triage) | 7 | **0,689** [zweryfikowane] |
| **DermaFoto, run 6, para cn42 + B3** | **7** | **0,776** |

Spadek z 0,885 na 0,636 między ISIC 2018 a ISIC 2019 tłumaczy się dwiema rzeczami: dołożeniem klas
SCC i „unknown" do zbioru testowego oraz dołączeniem BCN20000, czyli zdjęć „in the wild", trudniejszych
niż wyselekcjonowany HAM10000.

**Znaczenie dla pracy:** zbiór DermaFoto to dystrybucja ISIC 2019 (HAM10000 + BCN20000 + MSK) plus
zdjęcia telefonem z PAD-UFES-20, ale taksonomia siedmioklasowa bez SCC i bez „unknown". Czyli zadanie
pośrednie między tymi dwoma benchmarkami, i wynik też wypada pośrednio. Porównywanie surowego accuracy
między pracami jest w tej dziedzinie w dużej mierze porównywaniem trudności zbiorów testowych, a nie
jakości modeli.

---

## 2. Wyciek przez zdjęcia tej samej zmiany, zmierzony niezależnie

**[zweryfikowane]** `ham-triage`, repozytorium z audytem wycieku na HAM10000 (EfficientNet-B0 z `timm`,
bootstrap grupowany po zmianach): na podziale bez wycieku **balanced accuracy 0,689 [0,645, 0,736]**.
Model uczony i testowany na podziale losowym po zdjęciach ma przewagę **+0,104 [0,086, 0,123] balanced
accuracy** oraz **+0,148 [0,117, 0,177] czułości czerniaka**. Przy podziale losowym **około 70% czerniaków
w zbiorze testowym ma swoje rodzeństwo w treningu**, a około 40% wszystkich zdjęć testowych. Walidacja
zewnętrzna na zbiorze testowym ISIC 2018 pokazała, że model „przeciekający" i czysty są nieodróżnialne
(**−0,017 [−0,043, +0,010]**), co autorzy podsumowali zdaniem: *„the model did not get better, its test
set got easier"*.

Źródło: https://github.com/jackdoesjava/ham-triage

**Znaczenie dla pracy:** to jest **niezależne potwierdzenie własnego pomiaru DermaFoto**. Nasz spadek po
przejściu na podział grupowany to 84,2% → 72,6% accuracy, czyli 11,6 pp; ich przewaga wycieku to 10,4 pp
balanced accuracy. Dwa niezależne pomiary, ten sam rząd wielkości. Warto to zestawić w pracy w jednej tabeli.

---

## 3. Duplikaty i błędne etykiety w zbiorach ISIC

**[z wyszukiwarki]** Cassidy B., Kendrick C., Brodzicki A., Jaworek-Korjakowska J., Yap M.H.,
*Analysis of the ISIC image datasets: Usage, benchmarks and recommendations*, Medical Image Analysis,
2022, DOI 10.1016/j.media.2021.102305. Znaleźli duplikaty wewnątrz zbiorów i między nimi, w tym
rozrzucone między zbiorem treningowym a testowym. Po usunięciu **14 310 zdjęć-duplikatów** ze zbioru
treningowego najlepszy model osiągnął AUC czerniaka 0,80. Zwracają też uwagę na skrajne niezbalansowanie:
w ISIC 2019 czerniak to 9,6% przypadków, a znamiona ponad 50%. Repozytorium z listą duplikatów:
https://github.com/mmu-dermatology-research/isic_duplicate_removal_strategy

**[z wyszukiwarki]** Audyt jakości zbiorów dermatologicznych opublikowany w Nature Scientific Data (2025),
*Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets*: duplikaty,
wyciek między podziałami, **błędnie oznaczone zdjęcia** i brak dobrze zdefiniowanego podziału testowego.
W HAM10000 wskazano 18 nowo wykrytych par duplikatów oraz 2 pary bardzo podobnych zdjęć przypisanych
różnym zmianom.

Powiązane: *Towards Reliable Dermatology Evaluation Benchmarks*, arXiv:2309.06961 oraz
*Intrinsic Self-Supervision for Data Quality Audits*, arXiv:2305.17048.

**Znaczenie dla pracy:** uzasadnia zarówno kalibrowaną kontrolę duplikatów w naszych skryptach, jak i
plan czyszczenia etykiet w zbiorze treningowym. Teza „model myli się pewnie, bo uczy się cudzych
pomyłek" ma tu oparcie w literaturze, a nie tylko w naszej obserwacji mediany przewagi 0,501.

---

## 4. Metadane pacjenta to największa pojedyncza dźwignia

**[zweryfikowane]** *Adaptive class rebalancing and spatial-aware metadata fusion for long-tailed skin
lesion classification* (ISIC-ViT), Frontiers in Medicine, 2026, DOI 10.3389/fmed.2026.1841617.
ISIC 2019, podział grupowany po `lesion_id` 85/15, backbone ViT-Base/16 w 384 px.

| Wariant | Accuracy | Macro balanced accuracy |
|---|---|---|
| Sam obraz (ViT baseline) | 0,5601 | 0,6480 |
| Obraz + metadane (pełny model) | 0,7023 | 0,7543 |
| Pełny model na ich zbiorze walidacyjnym | 0,7961 | 0,8426 |

Różnica między wariantem obrazowym a multimodalnym to **+14,2 pp accuracy i +10,6 pp balanced accuracy**.
Funkcje straty w wersji rozszerzonej: class-balanced focal loss z efektywną liczbą próbek (β=0,999,
γ=2,0) oraz supervised contrastive loss jako regularyzator (λ=0,1); w wersji podstawowej ważona entropia
krzyżowa z wygładzaniem etykiet ε=0,05.

**Znaczenie dla pracy:** DermaFoto świadomie rezygnuje z metadanych (wiek, płeć, lokalizacja), bo system
ma działać na samym zdjęciu z telefonu. Ta liczba jest najlepszym możliwym uzasadnieniem tej decyzji i
jednocześnie najuczciwszym wytłumaczeniem, dlaczego surowe accuracy zatrzymuje się w okolicy 77%.

---

## 5. Klasyfikacja hierarchiczna

**[z wyszukiwarki]** *A Hierarchical Approach to Skin Lesion Classification*, ACM India Joint International
Conference on Data Science and Management of Data, 2019, DOI 10.1145/3297001.3297033. Modele CNN ułożone
w strukturę hierarchiczną, żeby każdy podmodel uczył się cech różnicujących konkretną grupę klas.
Najlepszy okazał się klasyfikator 5-stopniowy, zaraz za nim 2-stopniowy.

**[z wyszukiwarki]** *Two-Stage Fine-Tuning of ResNet50 for High-Sensitivity Melanoma Detection on
Dermoscopic Images*, arXiv:2606.17504. Ablacja potwierdza, że protokół dwuetapowy bije jednoetapowy,
z zyskiem czułości ponad 4 pp.

**Znaczenie dla pracy:** kierunek runu 7 był słuszny, wykonanie nie. Głowice siedziały na słabszym
modelu (B3, 0,736 wobec 0,772 dla ConvNeXt-Small) i mieszały się we wszystkich skierowanych zdjęciach,
a nie tylko przy niepewności.

---

## 6. Uczenie wstępne bez etykiet (SSL) na zdjęciach dermatoskopowych

**[z wyszukiwarki]** Chaves L. i in., *An Evaluation of Self-Supervised Pre-Training for Skin-Lesion
Analysis*, ISIC Workshop @ ECCV 2022, arXiv:2106.09229. Trzy potoki SSL porównane z mocną bazą
nadzorowaną na pięciu zbiorach testowych. Wniosek: SSL jest **szczególnie przydatne przy małej liczbie
etykiet** (poniżej 1500, a zwłaszcza poniżej 150 próbek), gdzie stabilizuje wyniki; przy pełnych danych
pozostaje jedynie „konkurencyjne" wobec bazy nadzorowanej.

**[z wyszukiwarki]** Osobne źródła podają, że DINO uczone na danych dermatologicznych bije odpowiednik
z ImageNetu o 5-8% AUC. Ta liczba wymaga potwierdzenia w źródle przed cytowaniem.

**Znaczenie dla pracy:** DermaFoto ma ponad 30 tysięcy etykiet, czyli jest w reżimie pełnych danych,
gdzie zysk z SSL jest niepewny. Jedyne niesprawdzone zastosowanie: 27 875 zdjęć z ISIC Archive, które
jako dane nadzorowane nie dały nic (run 4), mogłyby posłużyć jako dane bez etykiet.

---

## 7. Model jako wsparcie decyzji, a nie zamiast lekarza

**[z wyszukiwarki]** Tschandl P. i in., *Comparison of the accuracy of human readers versus
machine-learning algorithms for pigmented skin lesion classification: an open, web-based, international,
diagnostic study*, The Lancet Oncology, 2019, 20(7):938-947, DOI 10.1016/S1470-2045(19)30333-X.
Algorytmy uczenia maszynowego wypadły ogólnie lepiej niż eksperci przy rozpoznawaniu siedmiu typów
zmian barwnikowych, a trzy najlepsze algorytmy pobiły 27 lekarzy. **Dokładnych odsetków nie udało się
odczytać ze streszczeń; przed cytowaniem liczb trzeba sięgnąć do pełnego tekstu.**

**[z wyszukiwarki]** Tschandl P. i in., *Human-computer collaboration for skin cancer recognition*,
Nature Medicine, 2020, DOI 10.1038/s41591-020-0942-0. Wsparcie AI w postaci rozkładu prawdopodobieństw
podniosło trafność lekarzy o **13,3 pp**, a przy rogowaceniu słonecznym o **31,5 pp**; najwięcej
zyskiwali najmniej doświadczeni klinicyści.

**Znaczenie dla pracy:** uzasadnia interfejs DermaFoto (trzy propozycje plus flaga niepewności) oraz
tryb selektywny: model gorszy od eksperta nadal bywa użyteczny, jeśli jest podany jako sugestia obok
decyzji człowieka.

---

## 8. Granica diagnostyczna rogowacenie / keratoza / BCC

**[z wyszukiwarki]** *Enhancing dermatological diagnosis for differentiating actinic from seborrheic
keratosis using deep learning model*, PMC12528019. Odróżnienie rogowacenia słonecznego od keratozy
łojotokowej bywa trudne także dla dermatologów ze względu na podobieństwo wyglądu.

**[z wyszukiwarki]** Diagnostyka różnicowa keratozy łojotokowej obejmuje między innymi czerniaka,
znamię barwnikowe, rogowacenie słoneczne, barwnikowy BCC i SCC; odróżnienie powierzchownej keratozy
łojotokowej od barwnikowego rogowacenia bywa szczególnie trudne.

**[z wyszukiwarki]** Combalia M. i in., *BCN20000: Dermoscopic Lesions in the Wild*, arXiv:1908.02288.
Zbiór obejmuje zmiany trudne do sfotografowania i trudne diagnostycznie, w tym w miejscach
nietypowych - stąd jego wpływ na spadek wyników w ISIC 2019.

**Znaczenie dla pracy:** 134 z 655 zdjęć skierowanych do trójkąta keratynocytowego są mylone wewnątrz
tej grupy (11,0 pp accuracy), a mediana przewagi błędnej klasy wynosi 0,501. Literatura potwierdza,
że to granica trudna klinicznie, a nie artefakt modelu.

---

## 9. Zwycięzca ISIC 2019: metadane NIE pomogły

**[z wyszukiwarki]** Gessert N., Nielsen M., Shaikh M., Werner R., Schlaefer A., *Skin lesion
classification using ensembles of multi-resolution EfficientNets with meta data*, MethodsX, 2020,
arXiv:1910.03910. Pierwsze miejsce w obu zadaniach ISIC 2019.

| | Balanced accuracy |
|---|---|
| Walidacja krzyżowa 5-fold (własna) | **0,742** |
| Oficjalny test, zadanie 1 (**tylko obraz**) | **0,636** |
| Oficjalny test, zadanie 2 (**obraz + metadane**) | **0,634** |

Dwie rzeczy warte odnotowania. Po pierwsze, **metadane nie pomogły zwycięzcy** (0,634 wobec 0,636),
co stoi w sprzeczności z ablacją ISIC-ViT z punktu 4. Do pracy trzeba więc podać obie obserwacje:
w jednym badaniu metadane dają +14 pp, w innym nic. Prawdopodobne wyjaśnienie: przy bardzo silnym
modelu obrazowym i przesunięciu dystrybucji metadane przestają nieść nową informację.

Po drugie, **ich własna walidacja dała 0,742, a oficjalny test 0,636**, czyli 10,6 pp różnicy. Ten sam
mechanizm, który u nas daje 2-3 pp między walidacją a testem, u nich dał ponad dziesięć. Potwierdza,
że różnice między pracami to głównie różnice dystrybucji, a nie jakości modeli.

Technicznie: dwie strategie kadrowania dla zdjęć o różnych rozdzielczościach, ewaluacja
wielokadrowa (multi-crop), zestaw wielu EfficientNetów w różnych rozdzielczościach - większe
modele wypadały lepiej, a mieszanka rozdzielczości była świadomym wyborem pod kontekst wieloskalowy.

---

## 10. Modele fundamentowe dla dermatologii a licencje

**[z wyszukiwarki]** Google **Derm Foundation**: kod na Apache 2.0, ale **same wagi na licencji
Health AI Developer Foundations**, czyli nie jest to licencja w pełni swobodna. Raportowany zysk:
klasyfikator liniowy na jego zanurzeniach daje **10-15 pp accuracy więcej** niż standardowy BiT-M
przy różnych wielkościach zbioru treningowego.
https://developers.google.com/health-ai-developer-foundations/derm-foundation

**[z wyszukiwarki]** **DINOv2-base**, licencja Apache 2.0: liniowa sonda na HAM10000 daje
**78,78% accuracy**. Uwaga: prawdopodobnie na podziale losowym po zdjęciach, więc liczba jest
zawyżona wyciekiem i nie jest porównywalna z naszą.

**[z wyszukiwarki]** PanDerm oraz DermLIP: mocne wyniki przy liniowej sondzie, ale licencje
niekomercyjne - **wykluczone z zakresu tej pracy** decyzją przyjętą 2026-09-13.

**Znaczenie dla pracy:** jedyny w pełni swobodny kandydat to DINOv2 (Apache 2.0) albo EVA-02 (MIT),
oba uczone na zdjęciach ogólnych, nie dermatologicznych. Modele uczone na dermatologii mają albo
licencję niekomercyjną, albo licencję warunkową - to ograniczenie licencyjne, nie techniczne, i
warto je w pracy nazwać.

---

## 11. Kadrowanie po masce zmiany (rozszerzone przycinanie)

**[z wyszukiwarki]** *The effects of skin lesion segmentation on the performance of dermatoscopic
image classification*, Computer Methods and Programs in Biomedicine, 2020, arXiv:2008.12602.
Wnioski: **przycinanie daje lepsze wyniki niż zwykłe skalowanie**; strategia „rozszerzonego
przycinania" (dilated cropping) po masce segmentacji **istotnie poprawiła klasyfikację keratozy
łojotokowej**, natomiast **nie poprawiła istotnie klasyfikacji czerniaka** w żadnym scenariuszu.
Autorzy uznają rozszerzone przycinanie za najlepszy sposób wykorzystania masek w potoku klasyfikacji.

**[z wyszukiwarki]** *A Mutual Bootstrapping Model for Automated Skin Lesion Segmentation and
Classification*, arXiv:1903.03313: wzajemne wzmacnianie segmentacji i klasyfikacji podniosło średnie
AUC z 94,9% na 97,0% na walidacji ISIC-2017, czyli o 2,1 pp.

**Znaczenie dla pracy:** to jest **pojedyncze najciekawsze znalezisko tego przeglądu pod kątem
DermaFoto**. Keratoza łojotokowa to nasza najsłabsza klasa (czułość 0,630), a rogowacenie drugie od
końca (0,678). Mamy własny detektor Stage A (`backend/best.pt`, uczony na maskach ISIC 2018 Task 1),
którego nigdy nie użyliśmy do kadrowania danych treningowych Stage B - klasyfikator uczy się na
całych zdjęciach ze zbiorów. W TODO figuruje otwarty punkt „margines wokół ramki Stage A przy
przycinaniu", nigdy nie zrealizowany. Kierunek: przepuścić Stage A po całym zbiorze, wyciąć zmiany
z marginesem i wytrenować Stage B na takich kadrach.

---

## 12. Dlaczego prace raportują 90-98% na HAM10000

**[z wyszukiwarki]** Przykłady z lat 2025-2026: zestaw trzech transformerów (Swin-Tiny, ViT-Base,
DeiT-Small) z regionalną uwagą i meta-uczniem MLP raportuje **98,37% accuracy** i AUC 0,999 na
HAM10000; LRNet raportuje 90,6%; InceptionResNetV2 z miękką uwagą 90%.

Żadna z tych prac nie deklaruje podziału grupowanego po `lesion_id`. Przy podziale losowym po
zdjęciach, zgodnie z punktem 2, około 40% zdjęć testowych i 70% czerniaków ma rodzeństwo w treningu,
a sama ta różnica jest warta ponad 10 pp balanced accuracy. AUC 0,999 na zadaniu, w którym
dermatolodzy się mylą, jest w praktyce sygnaturą wycieku, a nie przełomu.

**Znaczenie dla pracy:** to jest materiał na osobny akapit. Nie chodzi o podważanie cudzej
uczciwości, tylko o pokazanie, że bez deklaracji sposobu podziału liczby z tej dziedziny nie są
porównywalne.

---

## 13. Model jest niedotrenowany: 4,6 przejścia przez zbiór

Policzone z `run6_ensemble_summary.json`, nie z literatury.

Zbiór treningowy runu 6 ma **51 947 zdjęć** (24 157 bazowych + 27 790 z archiwum ISIC). Przepis
używa `samples_per_epoch = 14000`, a najlepsze epoki wypadły na 16 (cn42), 10 (cn1337) i 20 (cn2024).
Czyli przy najlepszym checkpoincie model zobaczył:

| Model | Próbek | Przejść przez zbiór |
|---|---|---|
| cn42 | 238 000 | **4,6** |
| cn1337 | 154 000 | **3,0** |
| cn2024 | 294 000 | **5,7** |

Do tego losowanie jest zbalansowane klasowo z `class_balance_power = 1.0`, czyli **każda klasa dostaje
2000 losowań na epokę niezależnie od swojej liczności**. Dla znamion (24 502 zdjęcia) to 8% klasy na
epokę; przez 17 epok każde zdjęcie znamienia jest losowane średnio 1,4 raza, a **około 25% zdjęć
znamion nie zostaje pokazanych ani razu**. Dla włókniaka (609 zdjęć) to samo losowanie daje ponad
50 powtórzeń każdego zdjęcia.

Porównanie: zwycięskie rozwiązanie SIIM-ISIC 2020 (Ha, Liu i in., arXiv:2010.05351) trenowało modele
po 15-18 epok na pełnym zbiorze ~33 tys. zdjęć przy losowaniu naturalnym, czyli **około 500 tys.
próbek na model**, w rozdzielczościach do 896 px, w zestawie 18 modeli.

**Znaczenie dla pracy:** to jest najprawdopodobniej powód, dla którego run 4 nie dał nic. Dołożenie
27 790 zdjęć przy niezmienionym budżecie 14 000 próbek na epokę **nie zwiększyło ilości obliczeń ani o
jedną próbkę** - zmieniło tylko to, które zdjęcia są losowane. Model nie miał jak wykorzystać nowych
danych, bo nigdy ich nie zobaczył. Wniosek „więcej danych nie pomaga" z runu 4 jest więc
**przedwczesny**: nie przetestowano więcej danych, tylko te same obliczenia rozłożone na większą pulę.

---

## 14. Strategia losowania a metryka, którą optymalizujemy

**[do weryfikacji w źródle]** Kang B. i in., *Decoupling Representation and Classifier for Long-Tailed
Recognition*, ICLR/ICCV 2020, arXiv:1910.09217. Porównanie strategii losowania na ImageNet-LT
(kolejność wyników jest zgodna w obu odczytach, wartości bezwzględne różnią się między tabelami i
wymagają potwierdzenia w pełnym tekście):

| Strategia losowania | Ogólne accuracy |
|---|---|
| Naturalne (instance-balanced) | najniższe |
| Pełne zbalansowanie klas | +2 pp |
| **Pierwiastkowe (square-root)** | **+3 pp** |
| Progresywne (od naturalnego do zbalansowanego) | **+4 pp** |

Dodatkowo: **pełne zbalansowanie przeucza na klasach rzadkich**, a rozdzielenie uczenia cech od
uczenia klasyfikatora (cRT: cechy na losowaniu naturalnym, potem sam klasyfikator na zbalansowanym)
dokłada jeszcze 2-3 pp.

**Znaczenie dla DermaFoto:** `SHARED_RECIPE["class_balance_power"] = 1.0` jest zaszyte na stałe w
skrypcie i **nie ma dla niego flagi** - przez sześć runów nigdy nie zostało ruszone, mimo że funkcja
`lesion_balanced_weights` przyjmuje dowolną wartość. Pełne zbalansowanie to dokładnie ta strategia,
którą literatura wskazuje jako najgorszą dla ogólnego accuracy i jako przeuczającą na klasach rzadkich.

Trzeba jednak uczciwie zaznaczyć ograniczenie: **zbiór testowy DermaFoto jest budowany z limitem 300
zdjęć na klasę**, więc sam jest quasi-zbalansowany (BCC 23%, czerniak 21%, znamię 20%, keratoza 19%,
rogowacenie 12%, naczyniowe 2%, włókniak 2%). Optymalny rozkład treningowy nie jest więc ani naturalny,
ani jednostajny, tylko **taki jak rozkład testowy**. Zmierzony wcześniej sufit korekty rozkładu klas
po treningu (run 5) wynosił +1,0 pp accuracy kosztem 2 pp balanced accuracy - to jest realistyczne
oszacowanie zysku z tej dźwigni, a nie 3-4 pp z ImageNet-LT.

---

## 15. Rozdzielczość: obecny potok traci detal, który mamy

Policzone z konfiguracji, nie z literatury. Skrypty zapisują zbiór z `--resize-to 448`
(`img.thumbnail((448, 448))`), a HAM10000 ma natywnie **600x450**. Czyli **zapis do 448 px zmniejsza
zdjęcia HAM10000**, zamiast je zostawić. Run 6 z FixRes w 448 px nie mógł zadziałać nie dlatego, że
detalu nie ma, tylko dlatego, że został wyrzucony na etapie budowania zbioru.

Run 7 przebudował zbiór do 640 px dla głowicy trójkąta i zajęło to **47 sekund**, a nie zakładane
10 minut. Kod jest gotowy.

Zwycięzca ISIC 2019 (Gessert i in.) uznał mieszankę rozdzielczości za świadomy wybór pod kontekst
wieloskalowy, a zwycięzca SIIM-ISIC 2020 trenował w rozdzielczościach do 896 px.

**Zastrzeżenie:** zdjęcia z archiwum ISIC są ograniczone do 448 px, więc przebudowa do 640 px pomaga
tylko zdjęciom z HAM10000, ISIC 2019 i PAD, czyli 24 157 z 51 947 zdjęć treningowych oraz **całemu
zbiorowi walidacyjnemu i testowemu**.

---

## 16. BCN20000: jak radzą sobie na nim sami autorzy

**[zweryfikowane]** Hernández-Pérez C. i in., *BCN20000: Dermoscopic Lesions in the Wild*,
Scientific Data, 2024, DOI 10.1038/s41597-024-03387-w. 18 946 zdjęć, 5 583 zmiany, 8 klas plus
klasa spoza rozkładu w zbiorze testowym.

Autorzy wytrenowali sześć modeli (ResNet-18/34/50, EfficientNet-B0/B1/B2) i podają **balanced
accuracy**:

| Model | Bez kadrowania | Z kadrowaniem |
|---|---|---|
| EfficientNet-B2 (najlepszy) | 0,4514 ± 0,025 | **0,4605 ± 0,046** |
| EfficientNet-B0 | 0,4395 ± 0,025 | 0,4562 ± 0,045 |

Usunięcie czarnej ramki dało średnio +2,5 pp. Autorzy piszą wprost, że zbiór jest celowo
trudniejszy niż wyselekcjonowane benchmarki, i cytują wcześniejsze prace, według których
**czołowe metody tracą ponad 20 pp na zbiorach lepiej oddających realia kliniczne** niż HAM10000.
Trudność biorą ze zmian w miejscach nietypowych (paznokcie, błony śluzowe), zmian
niemieszczących się w przysłonie dermatoskopu, zmian odbarwionych i przypadków spoza rozkładu.

**Znaczenie dla DermaFoto:** podzbiór BCN20000 + MSK w naszym teście daje **accuracy 0,7415 i
balanced 0,7123** przy 7 klasach. Autorzy zbioru na własnych danych mają 0,46 balanced przy 8
klasach z klasą spoza rozkładu. Taksonomie są różne, więc to nie jest porównanie jeden do
jednego, ale różnica rzędu 25 punktów pokazuje, że 0,74 na tej części **nie jest wynikiem słabym**.

---

## 17. HAM10000 przy podziale grupowanym: ile naprawdę osiągają inni

**[z wyszukiwarki]** Zestawienie uczciwych wyników na HAM10000 z podziałem po zmianach albo po
pacjentach, 7 klas:

| Praca / repozytorium | Wynik |
|---|---|
| Audyt wycieku z korektą na poziomie zmiany | **78,41% ± 0,74 accuracy** (pięć ziaren, przedziały Wilsona) |
| ResNet-50 z podziałem świadomym zmiany | **82,23% accuracy** |
| Inna implementacja bez wycieku | **77,4% accuracy** |
| `ham-triage` (EfficientNet-B0) | **0,689 balanced accuracy** |

Ten sam audyt podaje, że przy podziale podatnym na wyciek **1 095 z 4 810 zmian (22,8%)
przechodzi przez granicę podziału**.

**Znaczenie dla DermaFoto:** nasz podzbiór HAM10000 (n=384, zestaw trzech modeli) daje
**accuracy 0,8568 i balanced 0,8500**, czyli **powyżej opublikowanego przedziału uczciwych
wyników** (77-82% accuracy).

Zastrzeżenie do wpisania w pracy: to nie jest pełny zbiór testowy HAM10000, tylko podzbiór
naszego testu (limit 300 zdjęć na klasę, więc inny rozkład klas), a model był uczony także na
ISIC 2019, archiwum ISIC i PAD-UFES-20. Uczciwa interpretacja brzmi: **trening na szerszych,
bardziej zróżnicowanych danych podnosi wynik na dystrybucji HAM10000 powyżej tego, co osiągają
modele uczone na samym HAM10000.**

---

## 18. PAD-UFES-20 (zdjęcia telefonem)

**[z wyszukiwarki]** Opublikowane wyniki klasyfikacji 6-klasowej na PAD-UFES-20: **74,62%** oraz
**73%** accuracy (MobileNetV2); najlepsza zgłoszona **balanced accuracy około 80%**.

**Znaczenie dla DermaFoto:** nasz podzbiór PAD daje 0,8725 accuracy i 0,7746 balanced, ale
**nie jest to porównywalne**: mamy tylko 4 klasy z 7 obecne w tych 102 zdjęciach, a PAD-UFES-20
był w zbiorze treningowym. Tej liczby nie należy zestawiać z literaturą.

---

## Lista cytowań do bibliografii

1. Cassidy B., Kendrick C., Brodzicki A., Jaworek-Korjakowska J., Yap M.H., *Analysis of the ISIC image datasets: Usage, benchmarks and recommendations*, Medical Image Analysis, vol. 75, 2022, 102305. DOI: 10.1016/j.media.2021.102305
2. Tschandl P., Rosendahl C., Kittler H., *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data, vol. 5, 2018, 180161. DOI: 10.1038/sdata.2018.161
3. Combalia M. i in., *BCN20000: Dermoscopic Lesions in the Wild*, arXiv:1908.02288, 2019
4. Tschandl P. i in., *Comparison of the accuracy of human readers versus machine-learning algorithms for pigmented skin lesion classification: an open, web-based, international, diagnostic study*, The Lancet Oncology, vol. 20, nr 7, 2019, s. 938-947. DOI: 10.1016/S1470-2045(19)30333-X
5. Tschandl P. i in., *Human-computer collaboration for skin cancer recognition*, Nature Medicine, vol. 26, 2020, s. 1229-1234. DOI: 10.1038/s41591-020-0942-0
6. *Adaptive class rebalancing and spatial-aware metadata fusion for long-tailed skin lesion classification*, Frontiers in Medicine, 2026. DOI: 10.3389/fmed.2026.1841617
7. Chaves L. i in., *An Evaluation of Self-Supervised Pre-Training for Skin-Lesion Analysis*, ISIC Workshop @ ECCV 2022, arXiv:2106.09229
8. *A Hierarchical Approach to Skin Lesion Classification*, ACM India Joint International Conference on Data Science and Management of Data, 2019. DOI: 10.1145/3297001.3297033
9. *Towards Reliable Dermatology Evaluation Benchmarks*, arXiv:2309.06961
10. *Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets*, Scientific Data, 2025
11. Gessert N. i in., *Skin Lesion Classification Using Ensembles of Multi-Resolution EfficientNets with Meta Data*, arXiv:1910.03910, 2019 (zwycięskie rozwiązanie ISIC 2019)
12. ISIC 2018 Challenge Task 3: Lesion Diagnosis, https://challenge.isic-archive.com/landing/2018/47/
13. ISIC 2019 Challenge, https://challenge2019.isic-archive.com/
14. *The effects of skin lesion segmentation on the performance of dermatoscopic image classification*, Computer Methods and Programs in Biomedicine, 2020, arXiv:2008.12602
15. *A Mutual Bootstrapping Model for Automated Skin Lesion Segmentation and Classification*, arXiv:1903.03313
16. Google Health AI Developer Foundations, *Derm Foundation*, https://developers.google.com/health-ai-developer-foundations/derm-foundation
17. Oquab M. i in., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193 (licencja Apache 2.0)
18. *Multi-paradigm Vision Transformer ensemble with regional attention and MLP meta-fusion for explainable dermoscopic skin lesion classification*, 2026, PMC13518149
19. Kang B., Xie S., Rohrbach M., Yan Z., Gordo A., Feng J., Kalantidis Y., *Decoupling Representation and Classifier for Long-Tailed Recognition*, ICLR 2020, arXiv:1910.09217
20. Ha Q., Liu B., Liu F., *Identifying Melanoma Images using EfficientNet Ensemble: Winning Solution to the SIIM-ISIC Melanoma Classification Challenge*, arXiv:2010.05351, 2020
21. Zhang Y. i in., *Deep Long-Tailed Learning: A Survey*, arXiv:2110.04596
22. Hernández-Pérez C. i in., *BCN20000: Dermoscopic Lesions in the Wild*, Scientific Data, vol. 11, 2024. DOI: 10.1038/s41597-024-03387-w
23. Pacheco A.G.C. i in., *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones*, Data in Brief, vol. 32, 2020, 106221

---

## Wnioski dla DermaFoto

1. **Nie ma jednego „sufitu 77%" dla tej dziedziny.** Jest silna zależność wyniku od dystrybucji zbioru
   testowego: 0,885 na wyselekcjonowanym HAM10000, około 0,64 na ISIC 2019 ze zdjęciami „in the wild"
   i dodatkowymi klasami. DermaFoto testuje się na mieszance pośredniej i wynik też jest pośredni.
2. **Na uczciwym podziale, bez metadanych, 0,776 balanced accuracy jest powyżej tego, co publikują.**
   Najbliższe porównywalne liczby to 0,648 (ISIC-ViT, tylko obraz) i 0,689 (ham-triage na HAM10000).
3. **Największa niewykorzystana dźwignia to metadane pacjenta, +14,2 pp accuracy**, świadomie odrzucona
   ze względu na charakter aplikacji. To należy zapisać w ograniczeniach pracy.
4. **Do sprawdzenia bez ponownego treningu:** rozbicie wyników na zbiory źródłowe (HAM10000 kontra
   BCN20000 kontra MSK kontra PAD-UFES-20). Jeśli podzbiór HAM10000 wypada wyraźnie wyżej, jest to
   liczba bezpośrednio porównywalna z literaturą ISIC 2018, a rozrzut między źródłami sam w sobie jest
   wynikiem wartym opisania.
5. **Do sprawdzenia treningiem:** class-balanced focal loss plus supervised contrastive regularyzator,
   czyszczenie etykiet w zbiorze treningowym, gałąź specjalistyczna na mocniejszym modelu z mieszaniem
   bramkowanym.
