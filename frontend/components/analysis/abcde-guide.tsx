const CRITERIA = [
  { letter: 'A', title: 'Asymetria', text: 'jedna połowa zmiany różni się od drugiej' },
  { letter: 'B', title: 'Brzegi', text: 'nieregularne, postrzępione lub zatarte' },
  { letter: 'C', title: 'Kolor', text: 'niejednolity, kilka odcieni brązu, czerni lub czerwieni' },
  { letter: 'D', title: 'Średnica', text: 'powyżej 6 mm' },
  { letter: 'E', title: 'Ewolucja', text: 'zmiana wyglądu, rozmiaru lub pojawienie się objawów' },
];

export function AbcdeGuide() {
  return (
    <section className="rounded-lg border border-line bg-surface p-5">
      <h2 className="text-sm font-semibold text-ink">Reguła ABCDE</h2>
      <p className="mt-1 text-sm text-ink-muted">
        Niezależnie od wyniku analizy zgłoś się do dermatologa, jeśli zmiana spełnia którekolwiek
        z kryteriów:
      </p>
      <dl className="mt-4 space-y-2.5">
        {CRITERIA.map((item) => (
          <div key={item.letter} className="flex gap-3 text-sm">
            <dt className="flex h-6 w-6 shrink-0 items-center justify-center rounded bg-brand-soft font-mono text-xs font-medium text-brand">
              {item.letter}
            </dt>
            <dd className="text-ink-muted">
              <span className="font-medium text-ink">{item.title}</span> — {item.text}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
