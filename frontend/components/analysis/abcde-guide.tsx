const CRITERIA = [
  { letter: 'A', title: 'Asymetria', text: 'jedna połowa wygląda inaczej niż druga' },
  { letter: 'B', title: 'Brzegi', text: 'nierówne, poszarpane albo rozmyte' },
  { letter: 'C', title: 'Kolor', text: 'kilka odcieni naraz, np. brąz, czerń i czerwień' },
  { letter: 'D', title: 'Średnica', text: 'więcej niż 6 mm, czyli mniej więcej jak gumka na ołówku' },
  { letter: 'E', title: 'Ewolucja', text: 'zmiana rośnie, zmienia wygląd, swędzi albo krwawi' },
];

export function AbcdeGuide() {
  return (
    <section className="rounded-lg border border-line bg-surface p-5">
      <h2 className="text-base font-semibold text-ink">Na co zwrócić uwagę</h2>
      <p className="mt-1 text-sm text-ink-muted">
        Dermatolodzy używają reguły ABCDE. Jeśli zauważysz u siebie którąś z tych cech, idź do
        lekarza bez względu na wynik analizy.
      </p>
      <dl className="mt-4 space-y-2.5">
        {CRITERIA.map((item) => (
          <div key={item.letter} className="flex gap-3 text-sm">
            <dt className="flex h-6 w-6 shrink-0 items-center justify-center rounded bg-brand-soft font-mono text-xs font-medium text-brand">
              {item.letter}
            </dt>
            <dd className="text-ink-muted">
              <span className="font-medium text-ink">{item.title}:</span> {item.text}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
