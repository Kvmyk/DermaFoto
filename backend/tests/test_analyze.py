"""Testy endpointu `/analyze`: kontrakt odpowiedzi i reguły oznaczania niepewności.

Modele są atrapami (patrz `conftest.py`), więc testy nie mówią nic o jakości
klasyfikacji. Sprawdzają to, co łatwo zepsuć przy zmianie kodu: kiedy wynik jest
oznaczany jako niepewny, co się dzieje przy brakujących wagach i czy ramka nigdy
nie wychodzi poza zdjęcie.
"""

from __future__ import annotations

import main
import pytest
from conftest import FakeBox, FakeClassifier, FakeDetector


def post_image(client, jpeg_bytes, size=(640, 480)):
    return client.post(
        "/analyze",
        files={"file": ("zmiana.jpg", jpeg_bytes(size), "image/jpeg")},
    )


def test_health_check(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "status" in response.json()


def test_analyze_without_detector_returns_503(client, backend_state, jpeg_bytes):
    backend_state(detector=None, classifier=None)
    response = post_image(client, jpeg_bytes)
    assert response.status_code == 503
    assert "best.pt" in response.json()["detail"]


def test_non_image_upload_is_rejected(client, backend_state, jpeg_bytes):
    backend_state(detector=FakeDetector([]), classifier=None)
    response = client.post("/analyze", files={"file": ("notatka.txt", b"abc", "text/plain")})
    assert response.status_code == 400


def test_no_detection_abstains_globally(client, backend_state, jpeg_bytes):
    backend_state(detector=FakeDetector([]), classifier=None)
    body = post_image(client, jpeg_bytes).json()
    assert body["global_uncertain"] is True
    assert body["uncertain"] is True
    assert body["reasons"] == ["no_lesion_detected"]
    assert body["detections"] == []


def test_detection_below_threshold_is_dropped(client, backend_state, jpeg_bytes):
    """Ramka poniżej progu detekcji nie może trafić do klasyfikatora."""
    weak = FakeBox([10, 10, 100, 100], conf=main.DETECTION_CONFIDENCE_THRESHOLD - 0.01)
    classifier = FakeClassifier([("melanoma", 0.9), ("melanocytic_nevus", 0.05), ("dermatofibroma", 0.05)])
    backend_state(detector=FakeDetector([weak]), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()
    assert body["global_uncertain"] is True
    assert classifier.seen_crops == []


def test_confident_prediction_is_not_flagged(client, backend_state, jpeg_bytes):
    box = FakeBox([10, 20, 210, 220], conf=0.9)
    classifier = FakeClassifier([("melanocytic_nevus", 0.92), ("melanoma", 0.05), ("dermatofibroma", 0.03)])
    backend_state(detector=FakeDetector([box]), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()

    assert body["uncertain"] is False
    assert body["reasons"] == []
    assert body["mode"] == "detection"
    assert len(body["detections"]) == 1
    detection = body["detections"][0]
    assert detection["label"] == "melanocytic_nevus"
    assert detection["confidence"] == pytest.approx(0.92)
    assert len(detection["top_predictions"]) == 3
    assert classifier.seen_crops == [(200, 200)]


def test_low_confidence_sets_reason(client, backend_state, jpeg_bytes):
    box = FakeBox([10, 10, 110, 110], conf=0.9)
    low = main.CLASSIFICATION_CONFIDENCE_THRESHOLD - 0.05
    classifier = FakeClassifier([("melanoma", low), ("basal_cell_carcinoma", 0.1), ("melanocytic_nevus", 0.05)])
    backend_state(detector=FakeDetector([box]), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()

    assert body["uncertain"] is True
    assert "low_classification_confidence" in body["reasons"]


def test_small_margin_sets_reason(client, backend_state, jpeg_bytes):
    """Dwie klasy blisko siebie to niepewność, nawet gdy pewność jest wysoka."""
    box = FakeBox([10, 10, 110, 110], conf=0.9)
    top = main.CLASSIFICATION_CONFIDENCE_THRESHOLD + 0.2
    second = top - main.CLASSIFICATION_MARGIN_THRESHOLD / 2
    classifier = FakeClassifier([("melanoma", top), ("melanocytic_nevus", second), ("dermatofibroma", 0.01)])
    backend_state(detector=FakeDetector([box]), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()

    assert body["uncertain"] is True
    assert "low_classification_margin" in body["reasons"]
    assert "low_classification_confidence" not in body["reasons"]


def test_urgent_label_still_reports_uncertainty(client, backend_state, jpeg_bytes):
    """Regresja: niepewność musi być raportowana także dla klas wysokiego ryzyka.

    Dawna wersja interfejsu ukrywała ostrzeżenie dokładnie wtedy, gdy model
    wskazywał czerniaka. Backend nigdy nie powinien tej informacji gubić.
    """
    box = FakeBox([10, 10, 110, 110], conf=0.9)
    low = main.CLASSIFICATION_CONFIDENCE_THRESHOLD - 0.1
    classifier = FakeClassifier([("melanoma", low), ("melanocytic_nevus", 0.2), ("benign_keratosis_like", 0.1)])
    backend_state(detector=FakeDetector([box]), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()

    assert body["detections"][0]["label"] == "melanoma"
    assert body["uncertain"] is True


def test_missing_classifier_degrades_to_plain_detection(client, backend_state, jpeg_bytes):
    """Brak wag Stage B nie może wywalić endpointu."""
    box = FakeBox([10, 10, 110, 110], conf=0.77)
    backend_state(detector=FakeDetector([box]), classifier=None)
    body = post_image(client, jpeg_bytes).json()

    detection = body["detections"][0]
    assert detection["label"] == "lesion"
    assert detection["confidence"] == pytest.approx(0.77)
    assert detection["top_predictions"] == []


def test_box_is_clamped_to_image_bounds(client, backend_state, jpeg_bytes):
    """Ramka wystająca poza zdjęcie nie może wywołać błędu przy przycinaniu."""
    box = FakeBox([-50, -20, 5000, 4000], conf=0.9)
    classifier = FakeClassifier([("vascular_lesion", 0.99), ("melanoma", 0.005), ("dermatofibroma", 0.005)])
    backend_state(detector=FakeDetector([box]), classifier=classifier)
    response = post_image(client, jpeg_bytes, size=(320, 240))

    assert response.status_code == 200
    assert classifier.seen_crops == [(320, 240)]


def test_detections_are_sorted_by_detection_confidence(client, backend_state, jpeg_bytes):
    boxes = [FakeBox([0, 0, 50, 50], conf=0.5), FakeBox([60, 60, 120, 120], conf=0.95)]
    classifier = FakeClassifier([("melanocytic_nevus", 0.9), ("melanoma", 0.06), ("dermatofibroma", 0.04)])
    backend_state(detector=FakeDetector(boxes), classifier=classifier)
    body = post_image(client, jpeg_bytes).json()

    assert len(body["detections"]) == 2
    assert body["detections"][0]["box"] == [60, 60, 120, 120]


def test_ensemble_rejects_mismatched_weights():
    """Zła konfiguracja w .env ma się ujawnić od razu, a nie po cichu."""
    with pytest.raises(ValueError):
        main.EnsembleClassifierBackend(["a.pt", "b.pt"], [1.0])
