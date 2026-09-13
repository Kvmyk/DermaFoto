/**
 * Guide-frame geometry shared by the camera overlay and the crop.
 * The frame is a centred square whose side is this fraction of the
 * shorter viewport edge.
 */
export const GUIDE_FRAME_RATIO = 0.72;

/**
 * Crops a webcam screenshot to the on-screen guide frame. The video is
 * rendered with `object-fit: cover`, so the visible region has to be
 * reconstructed before mapping the frame back to image pixels.
 */
export function cropToGuideFrame(
  screenshotDataUrl: string,
  viewportWidth: number,
  viewportHeight: number,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onerror = () => reject(new Error('Nie udało się zrobić zdjęcia. Spróbuj jeszcze raz.'));
    img.onload = () => {
      const iW = img.naturalWidth;
      const iH = img.naturalHeight;

      const scale = Math.max(viewportWidth / iW, viewportHeight / iH);
      const offsetX = (iW * scale - viewportWidth) / 2;
      const offsetY = (iH * scale - viewportHeight) / 2;

      const sideOnScreen = GUIDE_FRAME_RATIO * Math.min(viewportWidth, viewportHeight);
      const frameLeft = (viewportWidth - sideOnScreen) / 2;
      const frameTop = (viewportHeight - sideOnScreen) / 2;

      const cropX = Math.max(0, Math.round((offsetX + frameLeft) / scale));
      const cropY = Math.max(0, Math.round((offsetY + frameTop) / scale));
      const cropW = Math.min(Math.round(sideOnScreen / scale), iW - cropX);
      const cropH = Math.min(Math.round(sideOnScreen / scale), iH - cropY);

      const canvas = document.createElement('canvas');
      canvas.width = cropW;
      canvas.height = cropH;
      const context = canvas.getContext('2d');
      if (!context) {
        resolve(screenshotDataUrl);
        return;
      }
      context.drawImage(img, cropX, cropY, cropW, cropH, 0, 0, cropW, cropH);
      resolve(canvas.toDataURL('image/jpeg', 0.92));
    };
    img.src = screenshotDataUrl;
  });
}

export const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

export function readImageFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
      reject(new Error('Ten format nie jest obsługiwany. Wybierz zdjęcie JPEG, PNG lub WebP.'));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      reject(new Error('To zdjęcie jest za duże. Limit to 15 MB.'));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Nie udało się wczytać pliku.'));
    reader.onloadend = () => resolve(reader.result as string);
    reader.readAsDataURL(file);
  });
}
