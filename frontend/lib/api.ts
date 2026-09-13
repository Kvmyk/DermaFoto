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
    throw new AnalysisError('Nie możemy połączyć się z serwerem. Sprawdź internet i spróbuj ponownie.');
  }

  if (!response.ok) {
    if (response.status === 503) {
      throw new AnalysisError('Serwer analizy jest chwilowo niedostępny. Spróbuj za kilka minut.');
    }
    if (response.status === 400) {
      throw new AnalysisError('Tego pliku nie da się otworzyć jako zdjęcia. Wybierz plik JPEG, PNG lub WebP.');
    }
    throw new AnalysisError(`Coś poszło nie tak (kod ${response.status}). Spróbuj ponownie.`);
  }

  return (await response.json()) as AnalysisResponse;
}
