export function SiteFooter() {
  return (
    <footer className="mt-12 border-t border-line bg-surface">
      <div className="mx-auto grid max-w-6xl gap-8 px-4 py-8 text-sm sm:px-6 md:grid-cols-3">
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">Ważne</h2>
          <p className="leading-relaxed text-ink-muted">
            DermaFoto nie stawia diagnozy i nie zastąpi wizyty u lekarza. Wynik to tylko wskazówka.
            Jeśli coś Cię niepokoi, idź do dermatologa, nawet jeśli wynik wygląda uspokajająco.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">
            Jak to działa
          </h2>
          <p className="leading-relaxed text-ink-muted">
            Najpierw detektor szuka zmian na zdjęciu. Potem klasyfikator ocenia każdą z nich i przypisuje
            ją do jednej z 7 kategorii. Modele uczyły się na publicznych zbiorach zdjęć HAM10000,
            ISIC 2019 i PAD-UFES-20.
          </p>
        </section>
        <section>
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-ink-subtle">
            Ograniczenia i prywatność
          </h2>
          <p className="leading-relaxed text-ink-muted">
            Modele uczyły się głównie na zdjęciach spod dermatoskopu. Nie oceniono skuteczności dla różnych
            fototypów skóry, a ocena zdjęć z telefonu ma ograniczony zakres. Twoje zdjęcie
            służy do analizy i aplikacja nie przechowuje go trwale. Podczas obsługi żądania serwer może użyć pliku tymczasowego.
          </p>
        </section>
      </div>
    </footer>
  );
}
