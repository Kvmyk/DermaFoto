"""Wspólna konfiguracja testów backendu.

`backend/main.py` wczytuje modele przy imporcie, a `ultralytics` ciągnie za sobą
PyTorch. Testy nie sprawdzają jakości modeli, tylko logikę endpointu `/analyze`:
progi niepewności, kształt odpowiedzi i zachowanie przy brakujących wagach.
Dlatego przed importem modułu podstawiane są atrapy zależności, a ścieżki do wag
celowo wskazują nieistniejące pliki - dzięki temu `det_model` i `cls_backend`
startują jako `None`, a poszczególne testy wstrzykują własne atrapy.
"""

from __future__ import annotations

import io
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


def _install_ultralytics_stub() -> None:
    """Atrapa `ultralytics`, żeby import `main` nie wymagał PyTorcha."""
    if "ultralytics" in sys.modules:
        return
    module = types.ModuleType("ultralytics")

    class _Yolo:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError("testy nie powinny wczytywać prawdziwego modelu")

    module.YOLO = _Yolo
    sys.modules["ultralytics"] = module


_install_ultralytics_stub()

# Ustawione przed importem `main`; `load_dotenv()` nie nadpisuje istniejących
# zmiennych środowiskowych, więc lokalny backend/.env nie wpłynie na testy.
os.environ["DERMAVISION_DETECTION_MODEL_PATH"] = "__brak_detektora__.pt"
os.environ["DERMAVISION_CLASSIFICATION_BACKEND"] = "ensemble"
os.environ["DERMAVISION_CLASSIFICATION_ENSEMBLE_MODEL_PATHS"] = "__brak_a__.pt,__brak_b__.pt"
os.environ["DERMAVISION_CLASSIFICATION_ENSEMBLE_WEIGHTS"] = "0.5,0.5"
os.environ["DERMAVISION_CLASSIFICATION_THRESHOLD"] = "0.65"
os.environ["DERMAVISION_CLASSIFICATION_MARGIN_THRESHOLD"] = "0.1"
os.environ["DERMAVISION_DETECTION_THRESHOLD"] = "0.45"

import main  # noqa: E402  (import musi nastąpić po podstawieniu atrap)


class _Value(list):
    """Udaje tensor na tyle, na ile korzysta z niego `main.analyze_image`."""

    def tolist(self) -> list:
        return list(self)


class FakeBox:
    def __init__(self, xyxy: list[float], conf: float) -> None:
        self.xyxy = [_Value(xyxy)]
        self.conf = [conf]


class FakeResult:
    def __init__(self, boxes: list[FakeBox]) -> None:
        self.boxes = boxes


class FakeDetector:
    """Zwraca z góry ustalone ramki, niezależnie od zdjęcia."""

    def __init__(self, boxes: list[FakeBox]) -> None:
        self._boxes = boxes

    def __call__(self, _image, **_kwargs) -> list[FakeResult]:
        return [FakeResult(self._boxes)]


class FakeClassifier:
    """Zwraca z góry ustaloną listę (etykieta, pewność), posortowaną malejąco."""

    def __init__(self, predictions: list[tuple[str, float]]) -> None:
        self.predictions = predictions
        self.seen_crops: list[tuple[int, int]] = []

    def predict(self, crop) -> list[tuple[str, float]]:
        self.seen_crops.append(crop.size)
        return list(self.predictions)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    return TestClient(main.app)


@pytest.fixture
def backend_state():
    """Pozwala podmienić modele w `main` i przywraca stan po teście."""
    original = (main.det_model, main.cls_backend)

    def configure(detector=None, classifier=None):
        main.det_model = detector
        main.cls_backend = classifier

    yield configure
    main.det_model, main.cls_backend = original


@pytest.fixture
def jpeg_bytes():
    def make(size: tuple[int, int] = (640, 480)) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", size, (200, 150, 140)).save(buffer, format="JPEG")
        return buffer.getvalue()

    return make
