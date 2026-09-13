import type { RiskLevel } from './types';

export interface LesionClassInfo {
  /** Polish display name. */
  name: string;
  /** Latin / international name, shown as a secondary line. */
  latinName: string;
  /** Primary ICD-10 code(s) for the diagnostic group. */
  icd10: string;
  risk: RiskLevel;
  description: string;
}

/**
 * The 7 Stage B classes (HAM10000 `akiec/bcc/bkl/df/mel/nv/vasc`).
 * Risk tiers drive the report's recommendation, not the model's confidence:
 * malignant -> high, premalignant -> moderate, usually benign -> low.
 */
export const LESION_CLASSES: Record<string, LesionClassInfo> = {
  melanoma: {
    name: 'Czerniak',
    latinName: 'Melanoma malignum',
    icd10: 'C43',
    risk: 'high',
    description:
      'Nowotwór złośliwy komórek barwnikowych. Wykryty wcześnie daje się skutecznie leczyć, dlatego nie warto zwlekać z wizytą.',
  },
  basal_cell_carcinoma: {
    name: 'Rak podstawnokomórkowy',
    latinName: 'Carcinoma basocellulare',
    icd10: 'C44',
    risk: 'high',
    description:
      'Najczęstszy nowotwór złośliwy skóry. Rośnie powoli i prawie nigdy nie daje przerzutów, ale trzeba go leczyć, bo niszczy okoliczne tkanki.',
  },
  actinic_keratoses: {
    name: 'Rogowacenie słoneczne',
    latinName: 'Keratosis actinica',
    icd10: 'L57.0',
    risk: 'moderate',
    description:
      'Szorstka, łuszcząca się zmiana, która pojawia się po latach wystawiania skóry na słońce. To zmiana przedrakowa, więc warto ją leczyć. Do tej grupy należy też choroba Bowena.',
  },
  benign_keratosis_like: {
    name: 'Łagodna keratoza',
    latinName: 'Keratosis benigna',
    icd10: 'L82',
    risk: 'low',
    description:
      'Niegroźne zmiany, np. brodawka łojotokowa albo plama soczewicowata posłoneczna (tzw. plama starcza).',
  },
  dermatofibroma: {
    name: 'Włókniak twardy',
    latinName: 'Dermatofibroma',
    icd10: 'D23',
    risk: 'low',
    description: 'Niegroźny, twardy guzek w skórze, najczęściej na nogach. Zwykle nie trzeba go leczyć.',
  },
  melanocytic_nevus: {
    name: 'Znamię melanocytarne',
    latinName: 'Naevus melanocyticus',
    icd10: 'D22',
    risk: 'low',
    description:
      'Zwykły pieprzyk. Najczęściej jest niegroźny, ale warto go obserwować według reguły ABCDE.',
  },
  vascular_lesion: {
    name: 'Zmiana naczyniowa',
    latinName: 'Laesio vascularis',
    icd10: 'D18.0',
    risk: 'low',
    description: 'Zmiana z naczyń krwionośnych, np. naczyniak. Zwykle jest łagodna.',
  },
};

export interface RiskInfo {
  label: string;
  recommendation: string;
  detail: string;
}

export const RISK_INFO: Record<RiskLevel, RiskInfo> = {
  high: {
    label: 'Wysokie ryzyko',
    recommendation: 'Umów wizytę u dermatologa jak najszybciej',
    detail:
      'Zmiana przypomina te, które mogą być nowotworem złośliwym. To jeszcze niczego nie przesądza, ale taką zmianę powinien szybko obejrzeć dermatolog, najlepiej pod dermatoskopem.',
  },
  moderate: {
    label: 'Podwyższone ryzyko',
    recommendation: 'Pokaż tę zmianę dermatologowi',
    detail:
      'Zmiana przypomina zmiany przedrakowe. Nie ma powodu do paniki, ale warto umówić wizytę w ciągu kilku najbliższych tygodni.',
  },
  low: {
    label: 'Niskie ryzyko',
    recommendation: 'Obserwuj zmianę',
    detail:
      'Zmiana przypomina te, które zwykle są niegroźne. Zerkaj na nią co jakiś czas. Jeśli urośnie, zmieni kształt lub kolor, zacznie swędzieć albo krwawić, idź do lekarza.',
  },
};

export const RISK_ORDER: Record<RiskLevel, number> = { high: 2, moderate: 1, low: 0 };

export const UNCERTAINTY_REASONS: Record<string, string> = {
  low_classification_confidence: 'Żadna z kategorii nie uzyskała wystarczająco wysokiego wyniku.',
  low_classification_margin: 'Model waha się między kilkoma kategoriami.',
  no_lesion_detected: 'Nie znaleźliśmy na zdjęciu zmiany skórnej.',
};

export function getLesionClass(label: string): LesionClassInfo {
  return (
    LESION_CLASSES[label] ?? {
      name: label.replace(/_/g, ' '),
      latinName: '',
      icd10: '-',
      // Unknown labels are treated conservatively.
      risk: 'moderate',
      description: 'Tej kategorii nie mamy jeszcze w naszym opisie.',
    }
  );
}
