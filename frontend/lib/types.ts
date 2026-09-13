/** Mirrors the Pydantic schemas in `backend/main.py` (`AnalysisResponse`). */

export interface ClassificationPrediction {
  label: string;
  confidence: number;
}

export interface Detection {
  label: string;
  confidence: number;
  /** Bounding box in source-image pixels: [x1, y1, x2, y2]. */
  box: [number, number, number, number];
  description?: string | null;
  top_predictions?: ClassificationPrediction[];
}

export type UncertaintyReason =
  | 'low_classification_confidence'
  | 'low_classification_margin'
  | 'no_lesion_detected';

export interface AnalysisResponse {
  mode: 'classification' | 'detection';
  uncertain: boolean;
  threshold: number;
  global_uncertain?: boolean;
  reasons?: string[];
  detections: Detection[];
  top_predictions: ClassificationPrediction[];
}

export type RiskLevel = 'high' | 'moderate' | 'low';

export type WorkflowStep = 'capture' | 'review' | 'report';
