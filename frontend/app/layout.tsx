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
  title: 'DermaVision · Wstępna ocena zmian skórnych',
  description:
    'Narzędzie wspierające wstępną ocenę zmian skórnych z użyciem modeli uczenia maszynowego. Nie zastępuje konsultacji dermatologicznej.',
  applicationName: 'DermaVision',
};

export const viewport: Viewport = {
  themeColor: '#f5f4f0',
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
