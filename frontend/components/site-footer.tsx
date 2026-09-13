export function SiteFooter() {
  return (
    <footer className="mt-12 border-t border-line bg-surface">
      <div className="mx-auto grid max-w-6xl gap-8 px-4 py-8 text-sm sm:px-6 md:grid-cols-3">
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">
            Zastrzeżenie
          </h2>
          <p className="leading-relaxed text-ink-muted">
            DermaVision nie stawia diagnozy i nie zastępuje badania lekarskiego ani dermatoskopii.
            Wynik ma charakter orientacyjny. W razie jakichkolwiek wątpliwości skonsultuj się
            z dermatologiem.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">
            Jak działa analiza
          </h2>
          <p className="leading-relaxed text-ink-muted">
            Etap A lokalizuje zmiany na zdjęciu (detektor YOLO). Etap B klasyfikuje każdą z nich do
            jednej z 7 kategorii diagnostycznych. Klasyfikator trenowano na zbiorach HAM10000,
            ISIC 2019 i PAD-UFES-20.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">
            Ograniczenia i prywatność
          </h2>
          <p className="leading-relaxed text-ink-muted">
            Zbiory treningowe to głównie zdjęcia dermatoskopowe jasnej skóry, więc skuteczność na
            zdjęciach z telefonu i ciemniejszych fototypach może być niższa. Zdjęcie jest
            przetwarzane wyłącznie na potrzeby analizy i nie jest zapisywane.
          </p>
        </section>
      </div>
    </footer>
  );
}
