import type { AnalysisResponse } from './types';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://localhost:8000';

export class AnalysisError extends Error {}

export async function analyzeImage(imageDataUrl: string): Promise<AnalysisResponse> {
  const blob = await (await fetch(imageDataUrl)).blob();
  const extension = blob.type === 'image/png' ? 'png' : 'jpg';
  const formData = new FormData();
  formData.append('file', new File([blob], `lesion.${extension}`, { type: blob.type || 'image/jpeg' }));

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/analyze`, { method: 'POST', body: formData });
  } catch {
    throw new AnalysisError(
      'Brak połączenia z serwerem analizy. Sprawdź połączenie z internetem i spróbuj ponownie.',
    );
  }

  if (!response.ok) {
    if (response.status === 503) {
      throw new AnalysisError('Serwer analizy jest chwilowo niedostępny (modele nie zostały załadowane).');
    }
    if (response.status === 400) {
      throw new AnalysisError('Przesłany plik nie jest obsługiwanym obrazem.');
    }
    throw new AnalysisError(`Analiza nie powiodła się (kod ${response.status}). Spróbuj ponownie.`);
  }

  return (await response.json()) as AnalysisResponse;
}
