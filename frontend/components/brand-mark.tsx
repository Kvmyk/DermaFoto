interface BrandMarkProps {
  className?: string;
}

/** Dermatoscope-style reticle around a lesion silhouette. Mirrors `app/icon.svg`. */
export function BrandMark({ className = '' }: BrandMarkProps) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className}>
      <rect width="32" height="32" rx="7" fill="currentColor" />
      <circle cx="16" cy="16" r="9.5" fill="none" stroke="#fff" strokeWidth="2" />
      <path d="M16 4.5v3M16 24.5v3M4.5 16h3M24.5 16h3" stroke="#fff" strokeWidth="2" strokeLinecap="round" />
      <path
        d="M13.4 12.6c2.4-1.3 5.6-.4 6.1 2.3.5 2.6-1.3 5.3-4 5.1-2.9-.2-4.5-5.8-2.1-7.4z"
        fill="#fff"
      />
    </svg>
  );
}
