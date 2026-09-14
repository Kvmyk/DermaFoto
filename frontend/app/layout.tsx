import type { Metadata, Viewport } from 'next';
import { IBM_Plex_Mono, IBM_Plex_Sans } from 'next/font/google';
import './globals.css';

const plexSans = IBM_Plex_Sans({
  variable: '--font-plex-sans',
  subsets: ['latin', 'latin-ext'],
  weight: ['400', '500', '600', '700'],
});

const plexMono = IBM_Plex_Mono({
  variable: '--font-plex-mono',
  subsets: ['latin', 'latin-ext'],
  weight: ['400', '500'],
});

export const metadata: Metadata = {
  title: 'DermaFoto · Wstępna ocena zmian skórnych',
  description:
    'Zrób zdjęcie zmiany na skórze i sprawdź jej wstępną ocenę. DermaFoto nie zastępuje wizyty u dermatologa.',
  applicationName: 'DermaFoto',
};

export const viewport: Viewport = {
  themeColor: '#f3f6fa',
  viewportFit: 'cover',
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="pl">
      <body className={`${plexSans.variable} ${plexMono.variable} min-h-screen antialiased`}>
        {children}
      </body>
    </html>
  );
}
