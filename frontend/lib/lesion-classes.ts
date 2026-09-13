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
 * malignant → high, premalignant → moderate, usually benign → low.
 */
export const LESION_CLASSES: Record<string, LesionClassInfo> = {
  melanoma: {
    name: 'Czerniak',
    latinName: 'Melanoma malignum',
    icd10: 'C43',
    risk: 'high',
    description:
      'Nowotwór złośliwy wywodzący się z melanocytów. Wczesne rozpoznanie ma kluczowe znaczenie dla rokowania.',
  },
  basal_cell_carcinoma: {
    name: 'Rak podstawnokomórkowy',
    latinName: 'Carcinoma basocellulare',
    icd10: 'C44',
    risk: 'high',
    description:
      'Najczęstszy nowotwór złośliwy skóry. Rośnie powoli i rzadko daje przerzuty, ale wymaga leczenia.',
  },
  actinic_keratoses: {
    name: 'Rogowacenie słoneczne',
    latinName: 'Keratosis actinica',
    icd10: 'L57.0',
    risk: 'moderate',
    description:
      'Zmiana przedrakowa wywołana przewlekłą ekspozycją na UV, mogąca przejść w raka kolczystokomórkowego. Kategoria obejmuje też chorobę Bowena.',
  },
  benign_keratosis_like: {
    name: 'Łagodna keratoza',
    latinName: 'Keratosis benigna',
    icd10: 'L82',
    risk: 'low',
    description:
      'Łagodne zmiany rogowaciejące, m.in. brodawka łojotokowa, plama soczewicowata posłoneczna i keratoza liszajowata.',
  },
  dermatofibroma: {
    name: 'Włókniak twardy',
    latinName: 'Dermatofibroma',
    icd10: 'D23',
    risk: 'low',
    description:
      'Łagodny, twardy guzek skóry, najczęściej na kończynach dolnych. Zwykle nie wymaga leczenia.',
  },
  melanocytic_nevus: {
    name: 'Znamię melanocytarne',
    latinName: 'Naevus melanocyticus',
    icd10: 'D22',
    risk: 'low',
    description:
      'Łagodna zmiana barwnikowa („pieprzyk”). Warto obserwować ją pod kątem zmian według reguły ABCDE.',
  },
  vascular_lesion: {
    name: 'Zmiana naczyniowa',
    latinName: 'Laesio vascularis',
    icd10: 'D18.0',
    risk: 'low',
    description:
      'Naczyniaki, rogowiaki naczyniowe i ziarniniaki ropotwórcze. W większości zmiany łagodne.',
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
    recommendation: 'Zalecana pilna konsultacja dermatologiczna',
    detail:
      'Wynik wskazuje na podobieństwo do nowotworów złośliwych skóry. Umów wizytę u dermatologa w możliwie najkrótszym terminie, aby wykonać ocenę dermatoskopową.',
  },
  moderate: {
    label: 'Podwyższone ryzyko',
    recommendation: 'Zalecana planowa konsultacja dermatologiczna',
    detail:
      'Wynik wskazuje na podobieństwo do zmian przedrakowych. Skonsultuj go z dermatologiem w ciągu najbliższych tygodni.',
  },
  low: {
    label: 'Niskie ryzyko',
    recommendation: 'Zalecana obserwacja',
    detail:
      'Wynik wskazuje na podobieństwo do zmian zwykle łagodnych. Obserwuj je regularnie. Jeśli zmiana urośnie, zmieni kształt lub kolor, zacznie krwawić albo swędzieć, skonsultuj się z lekarzem.',
  },
};

export const RISK_ORDER: Record<RiskLevel, number> = { high: 2, moderate: 1, low: 0 };

export const UNCERTAINTY_REASONS: Record<string, string> = {
  low_classification_confidence: 'Pewność klasyfikacji jest poniżej progu wiarygodności.',
  low_classification_margin: 'Kilka kategorii uzyskało zbliżone wyniki.',
  no_lesion_detected: 'Na zdjęciu nie zlokalizowano zmiany skórnej.',
};

export function getLesionClass(label: string): LesionClassInfo {
  return (
    LESION_CLASSES[label] ?? {
      name: label.replace(/_/g, ' '),
      latinName: '',
      icd10: '—',
      // Unknown labels are treated conservatively.
      risk: 'moderate',
      description: 'Kategoria spoza słownika aplikacji.',
    }
  );
}
