# Plan detekcji i klasyfikacji zmian skórnych (v2)

## 1. Cel produktu
- Pipeline ma działać sekwencyjnie: **(A) wstępna detekcja zmiany** -> **(B) klasyfikacja typu zmiany**.
- System ma mieć kontrolowaną abstencję: gdy obraz nie wskazuje wiarygodnej zmiany, zwracamy `niepewne` zamiast wymuszonej diagnozy.
- Priorytet: ograniczyć fałszywe alarmy na zdjęciach zdrowej skóry.

## 2. Docelowy przepływ inferencji
1. Wejście: zdjęcie z telefonu/kamery.
2. Gate jakości obrazu (ostrość, ekspozycja, odbłyski, za mały obszar skóry).
3. Stage A: model detekcji/segmentacji zmiany (`lesion` vs tło).
4. Jeżeli brak wiarygodnej zmiany -> status `niepewne` (powód: `no_lesion_detected`).
5. Dla każdej wykrytej zmiany: crop + Stage B klasyfikacji.
6. Decyzja per zmiana: klasa lub `niepewne` na bazie progów i niepewności.
7. Odpowiedź JSON z pełnym uzasadnieniem (confidence, reason codes).

## 3. Logika „niepewne” (abstention policy)
- `niepewne_globalne = true`, gdy:
  - obraz nie przechodzi gate jakości, lub
  - Stage A nie wykryje zmiany powyżej progu `det_conf_min`, lub
  - wykryty obszar jest zbyt mały / niestabilny.
- `niepewne_per_lesion = true`, gdy:
  - `top1_conf < cls_conf_min`, lub
  - `top1 - top2 < cls_margin_min`, lub
  - entropia predykcji > `entropy_max`, lub
  - klasa OOD/unknown ma najwyższy score.
- Gdy `niepewne`, UI ma pokazywać komunikat typu: „Brak pewnej klasyfikacji, wykonaj lepsze zdjęcie lub skonsultuj dermatologa”.

## 4. Architektura modeli
- Stage A (lokalizacja): YOLOv8-seg lub YOLOv8-det (na start można od detekcji bbox dla prostszej integracji).
- Stage B (klasyfikacja): YOLOv8-cls / EfficientNet / ConvNeXt na cropach zmian.
- Opcjonalny Stage C (OOD): lekki detektor „nie znam tej klasy” (np. energia logitów / Mahalanobis / OpenMax) dla dodatkowej kontroli abstencji.

## 5. Strategia danych (najważniejsze)
### 5.1 Dane do detekcji zmiany (Stage A)
- ISIC 2018 Task 1 (segmentacja granic zmiany) - bardzo dobry start do nauki lokalizacji pojedynczej zmiany.
- PH2 - mały, ale dobrze opisany zbiór do sanity-checku segmentacji.

### 5.2 Dane do klasyfikacji (Stage B)
- HAM10000 - klasyczny zestaw 7 klas dermoskopowych (dobry baseline).
- BCN20000 - bardziej „dzikie” przypadki kliniczne + trudne lokalizacje + element OOD w teście.
- PAD-UFES-20 - zdjęcia ze smartfona (bliższe realnemu użyciu aplikacji mobilnej).
- DDI (Stanford) - mały, ale patologicznie potwierdzany i zróżnicowany względem fototypów.
- SCIN - zróżnicowane zdjęcia konsumenckie; dobre do poprawy odporności domenowej (z kontrolą jakości etykiet).

### 5.3 Dane „zdrowa skóra / brak zmiany”
- W praktyce najbezpieczniej zbudować **własny zestaw negatywny** (zdrowa skóra) z docelowego kanału (telefon, oświetlenie, dystans), bo publiczne zbiory zdrowej skóry są ograniczone i niespójne.
- Negatywy powinny obejmować: różne fototypy, części ciała, oświetlenie dzienne/sztuczne, odbłyski, skórę z piegami bez istotnej zmiany.

## 6. Jak łączyć datasety (rekomendowana kolejność)
1. Stage A: ISIC 2018 Task 1 (+ ewentualnie PH2) -> model lokalizacji.
2. Stage B baseline: HAM10000 -> podstawowy klasyfikator.
3. Adaptacja do realnych zdjęć: dołożyć PAD-UFES-20 + SCIN.
4. Poszerzenie rozkładu przypadków: dołożyć BCN20000 + DDI.
5. Na końcu kalibracja progów i abstencji na osobnym secie walidacyjnym z dużą reprezentacją zdrowej skóry.

## 7. Normalizacja etykiet między datasetami
- Zdefiniować docelową taksonomię (np. 7-9 klas + `unknown`).
- Utworzyć mapowanie klas źródłowych -> klasy docelowe.
- Przykład: `akiec` (HAM) i pokrewne etykiety mapować do jednej kategorii klinicznej, jeśli produkt nie wymaga dużej szczegółowości.

## 8. Split i walidacja
- Split na poziomie pacjenta/lesion ID (jeśli dostępne) -> brak leakage.
- Osobny test „in-the-wild” z telefonu.
- Osobny test „healthy-negative” (zdrowa skóra) do pomiaru false alarm rate.

## 9. Metryki sukcesu
- Stage A: recall zmiany, mAP50, liczba fałszywych detekcji na obraz zdrowej skóry.
- Stage B: balanced accuracy, macro F1, AUROC per klasa.
- Abstencja: coverage vs risk, ECE/Brier, odsetek poprawnych decyzji wśród nieodrzuconych przypadków.
- Produktowo: 
  - spadek „wymuszonych diagnoz” na zdrowej skórze,
  - akceptowalny czas inferencji end-to-end.

## 10. Zmiany w backend API
- Utrzymać `/analyze`, ale rozszerzyć odpowiedź:
- `mode`, `image_quality`, `global_uncertain`, `reasons[]`, `lesions[]`.
- Każda zmiana w `lesions[]`: `box/mask`, `det_conf`, `class_probs`, `top_class`, `top_conf`, `uncertain`, `uncertain_reasons[]`.
- Progi i flagi przez `.env`:
  - `DET_CONF_MIN`
  - `CLS_CONF_MIN`
  - `CLS_MARGIN_MIN`
  - `ENTROPY_MAX`
  - `MAX_LESIONS`

## 11. Plan wdrożenia (kolejność prac)
1. Uporządkowanie taksonomii i mapowania klas między datasetami.
2. Trening Stage A + walidacja na negatywach (zdrowa skóra).
3. Trening Stage B + kalibracja confidence (temperature scaling).
4. Implementacja polityki `niepewne` (global + per lesion).
5. Integracja do FastAPI `/analyze` i aktualizacja UI.
6. Testy terenowe telefonem i tuning progów pod minimalizację false alarmów.

## 12. Ryzyka i mitigacja
- Ryzyko: overfitting do dermoskopii.
  - Mitigacja: domieszka danych klinicznych/smartfonowych (PAD-UFES-20, SCIN), mocna augmentacja domenowa.
- Ryzyko: wymuszona klasyfikacja mimo słabego sygnału.
  - Mitigacja: twarda abstencja + OOD/unknown + walidacja coverage-risk.
- Ryzyko: bias względem fototypu.
  - Mitigacja: monitoring metryk per fototyp + większy udział zbiorów zróżnicowanych (DDI/SCIN).

## 13. Źródła datasetów (do połączenia)
- ISIC 2018 Challenge (Task 1/3): https://challenge.isic-archive.com/landing/2018/
- ISIC 2018 Task 1 (lesion boundary segmentation): https://challenge.isic-archive.com/landing/2018/45/
- HAM10000 (opis): https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/
- PAD-UFES-20 (Mendeley Data): https://data.mendeley.com/datasets/zr7vgbcyr2/1
- BCN20000 (opis Scientific Data): https://www.nature.com/articles/s41597-024-03387-w
- DDI (Stanford AIMI): https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images
- SCIN (Google dataset repo): https://github.com/google-research-datasets/scin
- PH2 (opis zbioru): https://paperswithcode.com/dataset/ph2

## 14. Minimalny scope na najbliższy sprint
- Stage A: detekcja `lesion` + globalne `niepewne`, bez pełnej klasyfikacji wieloklasowej.
- Dodanie pierwszego zestawu negatywnego „zdrowa skóra” do walidacji false alarmów.
- Dopiero po stabilizacji Stage A: uruchomienie Stage B i progów abstencji per zmiana.

