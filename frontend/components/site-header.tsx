import { BrandMark } from './brand-mark';

export function SiteHeader() {
  return (
    <header className="border-b border-line bg-surface">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-3">
          <BrandMark className="h-8 w-8 text-brand" />
          <div className="leading-tight">
            <p className="text-[15px] font-semibold tracking-tight text-ink">DermaVision</p>
            <p className="text-xs text-ink-subtle">Wstępna ocena zmian skórnych</p>
          </div>
        </div>
        <p className="hidden rounded-full border border-line px-3 py-1 text-xs text-ink-muted sm:block">
          Narzędzie poglądowe · nie jest wyrobem medycznym
        </p>
      </div>
    </header>
  );
}
