# Dane, licencje i cytowania

Zbiory danych i biblioteki, na których opiera się DermaFoto, z licencją, zakresem użycia w projekcie i wymaganymi cytowaniami. Licencje sprawdzone w źródłach 2026-09-14. Kopie z Kaggle nie zmieniają licencji: obowiązuje licencja oryginalnego zbioru.

**Zakres użycia:** projekt jest pracą inżynierską, czyli użyciem niekomercyjnym i edukacyjnym. Wszystkie zbiory poniżej na to pozwalają. Większość (CC BY-NC) **nie pozwala na użycie komercyjne**; przed ewentualnym komercyjnym wykorzystaniem aplikacji modele trzeba by przetrenować wyłącznie na danych CC-0 / CC-BY. To nie jest porada prawna; szczegóły warto potwierdzić z promotorem.

## Stage A: detekcja zmian (`backend/best.pt`)

Wagi pochodzą z `backend/colab/train_stage_a_detect_colab.py` (potwierdzone w metadanych checkpointu: `data=/content/derma_det/data.yaml`, `name=stage_a_detect`, YOLOv8n, 80 epok, 640 px, Ultralytics 8.4.47, trening 2026-05-06). Walidacja: precision 0,957, recall 0,915, mAP50 0,969, mAP50-95 0,705.

| Zbiór | Użycie | Licencja |
|---|---|---|
| ISIC 2018 Task 1 (segmentacja, maski zamienione na ramki); kopia Kaggle `tschandl/isic2018-challenge-task1-data-segmentation` | trening, walidacja i test detektora | CC BY-NC 4.0 |
| PH2; kopia Kaggle `spacesurfer/ph2-dataset` | **pobierany przez skrypt, ale nieużywany** w treningu | tylko badania i edukacja, bez redystrybucji i użytku komercyjnego |

Uwaga: zdjęcia ISIC 2018 Task 1 pokrywają się ze zdjęciami HAM10000/MSK używanymi w Stage B. Przy ocenie całego potoku (Stage A + B razem) trzeba wykluczyć zdjęcia, które detektor widział w treningu.

## Stage B: klasyfikacja zmian

| Zbiór | Użycie | Licencja |
|---|---|---|
| ISIC 2019 Training (HAM10000 + BCN20000 + MSK); kopia Kaggle `andrewmvd/isic-2019` | trening, walidacja, test | CC BY-NC 4.0 |
| HAM10000; kopia Kaggle `kmader/skin-cancer-mnist-ham10000` | metadane `lesion_id` i etykiety (zdjęcia są też w ISIC 2019) | CC BY-NC 4.0 |
| PAD-UFES-20; kopia Kaggle `mahdavi1202/skin-cancer` | trening, walidacja, test (zdjęcia ze smartfona) | CC BY 4.0 |
| ISIC Archive (planowany run 4) | dodatkowe dane treningowe | per zdjęcie: CC-0, CC BY 4.0 lub CC BY-NC 4.0 |

Wymagane oznaczenie ISIC 2019: *BCN_20000 Dataset: (c) Department of Dermatology, Hospital Clínic de Barcelona; HAM10000 Dataset: (c) by ViDIR Group, Department of Dermatology, Medical University of Vienna; MSK Dataset: (c) Anonymous.* Licencja: *Creative Commons Attribution-NonCommercial 4.0 International License.*

## Cytowania do pracy

Zbiory danych (formularze cytowań według stron ISIC Challenge i wydawców):

1. Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
2. Hernández-Pérez C., Combalia M., Podlipnik S., et al. *BCN20000: Dermoscopic lesions in the wild.* Scientific Data 11, 641 (2024). https://doi.org/10.1038/s41597-024-03387-w
3. Codella N. C. F., Gutman D., Celebi M. E., et al. *Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC).* 2017. arXiv:1710.05006. https://arxiv.org/abs/1710.05006 (zbiór MSK w ISIC 2018 i 2019)
4. Codella N., Rotemberg V., Tschandl P., et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* 2018. arXiv:1902.03368. https://arxiv.org/abs/1902.03368 (Stage A, ISIC 2018 Task 1)
5. Pacheco A. G. C., Lima G. R., Salomão A. S., et al. *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones.* Data in Brief 32, 106221 (2020). https://doi.org/10.1016/j.dib.2020.106221
6. Mendonça T., Ferreira P. M., Marques J. S., Marçal A. R. S., Rozeira J. *PH² - A dermoscopic image database for research and benchmarking.* 35th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), 2013, pp. 5437-5440. https://doi.org/10.1109/EMBC.2013.6610779 (tylko jeśli PH2 zostanie faktycznie użyty)
7. Jeśli run 4 użyje ISIC 2020: *International Skin Imaging Collaboration. SIIM-ISIC 2020 Challenge Dataset. https://doi.org/10.34970/2020-ds01* oraz Rotemberg V., Kurtansky N., Betz-Stablein B., et al. *A patient-centric dataset of images and metadata for identifying melanomas using clinical context.* Scientific Data 8, 34 (2021). https://doi.org/10.1038/s41597-021-00815-z
8. ISIC Archive (run 4): https://www.isic-archive.com, z atrybucją kolekcji i instytucji zapisaną per zdjęcie w metadanych (pole `attribution`); lista kolekcji do zacytowania zostanie ustalona po wyborze danych.

Metody i modele wykorzystane w treningu (cytowane w `TODO.md` i w skryptach):

9. Jocher G., Chaurasia A., Qiu J. *Ultralytics YOLOv8.* 2023. https://github.com/ultralytics/ultralytics (licencja AGPL-3.0)
10. Tan M., Le Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. arXiv:1905.11946
11. Liu Z., Mao H., Wu C.-Y., et al. *A ConvNet for the 2020s.* CVPR 2022. arXiv:2201.03545
12. Woo S., Debnath S., Hu R., et al. *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders.* CVPR 2023. arXiv:2301.00808 (layer-wise lr decay w runie 3)
13. Wightman R. *PyTorch Image Models (timm).* https://github.com/huggingface/pytorch-image-models (licencja Apache 2.0)
14. Ha Q., Liu B., Liu F. *Identifying Melanoma Images using EfficientNet Ensemble: Winning Solution to the SIIM-ISIC Melanoma Classification Challenge.* 2020. arXiv:2010.05351 (augmentacje w runach 2-3)
15. Cassidy B., Kendrick C., Brodzicki A., et al. *Analysis of the ISIC image datasets: Usage, benchmarks and recommendations.* Medical Image Analysis 75, 102305 (2022). https://doi.org/10.1016/j.media.2021.102305 (duplikaty i wyciek w zbiorach ISIC)

## Oprogramowanie

| Biblioteka | Licencja | Uwaga |
|---|---|---|
| Ultralytics (YOLOv8, Stage A) | AGPL-3.0 | przy udostępnianiu jako usługa sieciowa kod aplikacji musi być dostępny; przy użyciu komercyjnym potrzebna licencja Ultralytics |
| PyTorch, torchvision | BSD-3-Clause | |
| timm | Apache 2.0 | |
| FastAPI | MIT | |
| Next.js, React | MIT | |
