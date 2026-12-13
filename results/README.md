# Wyniki eksperymentów

Pliki pobrane z Colaba. Opis i wnioski do każdego eksperymentu są w `TODO.md`, skrypty w `backend/colab/` (indeks w `backend/colab/README.md`).

## stage_b/

| Folder | Skrypt | Zawartość | Status |
|---|---|---|---|
| `2026-08_original_split_single_models/` | `train_balanced_ham_isic_colab.py` (`test_metrics.json` = YOLOv8n-cls), `train_efficientnet_cls_colab.py`, `train_altbackbone_cls_colab.py`, `distill_ensemble_efficientnet_colab.py` | pojedyncze modele na starym splicie `balanced_yolo_cls`; `best_convnext_tiny_freeze.json` = dwufazowy ConvNeXt (odrzucony) | liczby zawyżone wyciekiem `lesion_id` |
| `2026-08-20_ensemble_b3_b5_calibration/` | `calibrate_ensemble_efficientnet_colab.py` | temperatura B5, sweep wag ensemble B3+B5 | stary split, historyczne |
| `2026-08-29_lesion_audit_FLAWED/` | `audit_lesion_split_colab.py` | podsumowanie audytu + `manifest.json` (statystyki grup po `lesion_id`) | **metodologicznie wadliwy**, wniosek nieważny |
| `2026-09-13_clinical_metrics/` | `evaluate_clinical_metrics_colab.py` | metryki kliniczne produkcji (lesion-clean, AUROC, kalibracja) + wykresy ROC/reliability | historyczna ocena wcześniejszej pary modeli |
| `2026-09-13_lesion_grouped_run1/` | `train_lesion_grouped_ensemble_colab.py` | run 1 retreningu na splicie grupowanym po zmianach | bez porównania z produkcją |
| `2026-09-14_improved_ensemble_run2/` | `train_improved_ensemble_colab.py` | run 2: przepis przeciw przeuczeniu, TTA, decyzja ensemble kontra pojedynczy model | acc 0,735 / AUROC 0,906 |
| `2026-09-14_highres_ensemble_run3/` | `train_highres_ensemble_colab.py` | run 3: 384 px, layer decay ConvNeXta, kalibrowany test duplikatów | acc 0,764 / bal acc 0,742 |
| `2026-09-14_isic_archive_run4/` | `train_isic_archive_ensemble_colab.py` | run 4: +27 790 zdjęć z ISIC Archive (27 875 wybranych przed odrzuceniem 85), ten sam przepis | acc 0,761 / bal acc 0,767, bez istotnej różnicy wobec runu 3 |
| `2026-09-19_run5_ensemble_max/` | `train_run5_max_ensemble_colab.py` | run 5: ConvNeXt-Small + EfficientNetV2-M + B3, wszystkie 7 kombinacji, wybór na czystym val | para ConvNeXt-S + V2-M acc 0,772 / bal acc 0,785; wybrana później para ConvNeXt-S + B3 acc 0,769 / bal acc 0,776; cel 80/80 nieosiągnięty |
| `2026-09-20_run6_seeds_fixres/` | `train_run6_seeds_fixres_colab.py` | run 6: trzy ziarna ConvNeXt-Small, SWA, FixRes 448 px, predykcje na walidacji i teście | cel 80% nieosiągnięty; para cn42+B3 acc 0,769 / bal acc 0,776 |
| `2026-09-20_run7_specialist_heads/` | `train_run7_specialist_heads_colab.py` | run 7: głowice specjalistyczne (trójkąt keratynocytowy, znamię/czerniak) i wielozadaniowy B3, predykcje na walidacji i teście | głowice odrzucone przez walidację (waga 0,0); acc 0,772 / bal acc 0,777, czułość czerniaka 0,831 wobec 0,877 dla pary z runu 6 |
| `2026-09-21_selective_mode_run6_pair/` | `selective_mode_run6_pair_colab.py` | tryb selektywny pary wdrożeniowej: próg pewności z walidacji, krzywa pokrycie-trafność, skład odrzuconych | **acc 0,815 / bal acc 0,828 przy pokryciu 90,1%** |
| `2026-09-22_run8_longer_highres/` | `train_run8_longer_highres_colab.py` | run 8: dłuższy trening, zbiór 640 px, wykładnik losowania + cRT, czyszczenie etykiet; `analiza_offline.md` = poprawki i rozbicie na źródła policzone lokalnie | cztery dźwignie bez zysku; zestaw 3 modeli 0,789/0,791 istotnie lepszy; **HAM10000 0,857 / BCN20000 0,742** |

Nowe wyniki: nowy folder `stage_a|stage_b/<data>_<nazwa_eksperymentu>/`.

## ../models/archive/

Wagi nieużywane w produkcji: `best_vasc.pt` (Stage A z dodanymi `vascular_lesion`, wycofany 2026-08-29), `old_ham.pt` (stary YOLO-cls).
