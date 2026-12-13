import { concentration as conc, count, percent as pct } from './format';
import { live, matrixShare, peak, t, totalFacilities, yearShare, type Chapter } from './story';

// German twin of CHAPTERS in story.ts: same ids, guards, live values and figures. Swiss spelling (ss, never ß).
const concentration = (v: number, unit: 'ng/l' | 'ng/kg') => conc(v, unit, 'de');
const percent = (share: number) => pct(share, 'de');
const factor = (f: number) => f.toFixed(1).replace(/\.0$/, '').replace('.', ',');
const n = live(count), pc = live(percent), yr = live((y: number) => String(y)), str = live((x: string) => x), fx = live(factor);

export const CHAPTERS_DE: Chapter[] = [
  {
    id: 'c1', title: 'Getestete Orte',
    text: (s) => t`Zwischen ${yr(s.places.first_year)} und ${yr(s.places.last_year)} haben Labore ${n(s.places.count)} Orte in Festland-Frankreich auf PFAS getestet. Sie haben ${n(s.places.samples)} Proben genommen.`,
    figure: (s) => ({ value: s.places.count, fmt: count, caption: t`getestete Orte` }),
    alt: (s) => `Karte von Festland-Frankreich mit Départements, eingefärbt nach ihrer höchsten PFAS-Stufe. ${count(s.places.count)} Orte wurden getestet.`,
  },
  {
    id: 'c2', title: 'Meist unter der Nachweisgrenze',
    text: (s) => t`${pc(s.below_detection)} dieser Proben zeigten keine PFAS über der Nachweisgrenze des Labors. Grün heisst: Ein Labor hat gesucht und unter den Chemikalien, nach denen es gesucht hat, nichts Messbares gefunden.`,
    figure: (s) => ({ value: s.below_detection, fmt: percent, caption: t`unter der Nachweisgrenze` }),
    alt: (s) => `Karte von Festland-Frankreich in 10-km-Zellen, eingefärbt nach Stufe. ${percent(s.below_detection)} der Proben zeigten nichts über der Nachweisgrenze; Zellen, in denen das für neun von zehn Proben gilt, sind verblasst.`,
  },
  {
    id: 'c3', title: 'Wasserarten',
    text: (s) => t`Die meisten Proben stammen aus Flüssen und Seen (${pc(matrixShare(s, 'surface'))}) und aus Grundwasser (${pc(matrixShare(s, 'ground'))}). Trinkwasser macht ${pc(matrixShare(s, 'drinking'))} aus. Boden, Sediment und Fisch werden in ng/kg gemessen und haben deshalb eine eigene Skala.`,
    figure: (s) => ({ value: matrixShare(s, 'surface'), fmt: percent, caption: t`Oberflächenwasser` }),
    alt: (s) => `Drei kleine Karten: Oberflächenwasser, Grundwasser und Trinkwasser, jeweils in 10-km-Zellen nach Stufe. Anteile an allen Proben: ${percent(matrixShare(s, 'surface'))}, ${percent(matrixShare(s, 'ground'))} und ${percent(matrixShare(s, 'drinking'))}.`,
  },
  {
    id: 'c4', title: 'Die Quellen',
    text: (s) => t`Die Daten führen ${n(s.sources.classes.producers)} PFAS-Produktionsstandorte, ${n(s.sources.classes.users)} bekannte PFAS-Anwender und ${n(s.sources.classes.presumptive)} Standorte, an denen PFAS wahrscheinlich verwendet werden: Flughäfen, Feuerlöschübungsplätze, Metallveredelung, Deponien.`,
    figure: (s) => ({ value: totalFacilities(s), fmt: count, caption: t`erfasste Standorte` }),
    alt: (s) => `Karte der erfassten Standorte nach Klasse: ${count(s.sources.classes.producers)} Hersteller, ${count(s.sources.classes.users)} bekannte Anwender, ${count(s.sources.classes.presumptive)} wahrscheinliche Anwender.`,
  },
  {
    id: 'c5', title: 'Distanz zählt', guard: 'near_higher',
    text: (s, near) => near
      ? t`Innerhalb von 5 km um einen Hersteller oder bekannten Anwender haben Labore in ${pc(s.distance.le5.detection_share)} der Proben PFAS nachgewiesen. Ab 50 km sinkt der Anteil auf ${pc(s.distance.gt50.detection_share)}.`
      : t`Innerhalb von 5 km um einen Hersteller oder bekannten Anwender haben Labore in ${pc(s.distance.le5.detection_share)} der Proben PFAS nachgewiesen, ab 50 km in ${pc(s.distance.gt50.detection_share)}.`,
    figure: (s) => ({ value: s.distance.le5.detection_share, fmt: percent, caption: t`nachgewiesen innerhalb von 5 km` }),
    alt: (s) => `Balken des Nachweisanteils nach Distanz, neben einer Karte mit Ringen bei 5, 25 und 50 km um einen Produktionsstandort. Nachweisanteil: ${percent(s.distance.le5.detection_share)} bis 5 km, ${percent(s.distance['5_25'].detection_share)} von 5 bis 25 km, ${percent(s.distance['25_50'].detection_share)} von 25 bis 50 km, ${percent(s.distance.gt50.detection_share)} ab 50 km.`,
  },
  {
    id: 'c6', title: 'Im Zeitverlauf', guard: 'detection_rising',
    text: (s, rising) => {
      const f = s.places.first_year, lf = s.places.last_full_year, p = peak(s);
      const head = t`Labore nahmen ${n(s.years.find((r) => r.year === f)?.samples ?? 0)} Proben im Jahr ${yr(f)} und ${n(p.samples)} im Jahr ${yr(p.year)}.`;
      return rising
        ? t`${head} Mehr Tests finden mehr PFAS, darum zählt der Vergleich der Anteile: ${pc(yearShare(s, f))} nachgewiesen im Jahr ${yr(f)}, ${pc(yearShare(s, lf))} im Jahr ${yr(lf)}.`
        : percent(yearShare(s, f)) === percent(yearShare(s, lf))
          ? t`${head} Der Anteil der Nachweise blieb von ${yr(f)} bis ${yr(lf)} bei ${pc(yearShare(s, lf))}.`
          : t`${head} Der Anteil der Nachweise ging von ${pc(yearShare(s, f))} im Jahr ${yr(f)} auf ${pc(yearShare(s, lf))} im Jahr ${yr(lf)}.`;
    },
    figure: (s) => ({ value: yearShare(s, s.places.last_full_year), fmt: percent, caption: t`nachgewiesen im Jahr ${yr(s.places.last_full_year)}` }),
    alt: (s) => `Diagramm der Proben pro Jahr von ${s.places.first_year} bis ${s.places.last_year}, mit dem Nachweisanteil als Linie. Nachweisanteil pro Jahr: ${s.years.map((y) => `${y.year} ${percent(y.detection_share)}`).join(', ')}.`,
  },
  {
    id: 'c7', title: 'Nahaufnahme',
    text: (s) => s.hotspot
      ? t`Rund um ${str(s.hotspot.name)} in ${str(s.hotspot.city)} lag der Median der Wasserproben innerhalb von 5 km bei ${str(concentration(s.hotspot.median, 'ng/l'))}. Das sind Messungen in der Nähe des Standorts. Um zu belegen, woher PFAS stammen, braucht es mehr als die Distanz.`
      : t`Kein Produktionsstandort in den Daten hat genug Wasserproben innerhalb von 5 km, um einen Hotspot zu nennen.`,
    figure: (s) => s.hotspot ? { value: s.hotspot.median, fmt: (v) => concentration(v, 'ng/l'), caption: t`Median innerhalb von 5 km` } : undefined,
    alt: (s) => s.hotspot ? `Nahaufnahme von ${s.hotspot.name} in ${s.hotspot.city} mit einem 5-km-Ring und ${count(s.hotspot.samples)} Wasserproben darin, eingefärbt nach Stufe.` : 'Keine Nahaufnahme.',
  },
  {
    id: 'labs', title: 'Nicht jedes Labor sucht dieselben Chemikalien',
    text: (s) => t`PFAS sind eine Familie von Chemikalien, nicht eine einzige. Die Proben stammen aus ${n(s.protocol?.programmes)} Überwachungsprogrammen, und jedes Labor wählt seine eigene Liste. Bei den ${pc(s.protocol?.known_share)} der Proben mit bekannter Liste haben Labore zwischen ${n(s.protocol?.substances_min)} und ${n(s.protocol?.substances_max)} Chemikalien analysiert, in der mittleren Probe ${n(s.protocol?.substances_median)}. Ein Labor, das nach mehr Chemikalien sucht, kann mehr finden, darum kann dasselbe Wasser unterschiedliche Summen ergeben. Das Programm, die Liste und sogar der Monat der Probenahme verändern, was ein Labor meldet. Sie beschreiben das Labor, nicht den Ort, und ein Punkt auf der Karte hat keines davon, darum nimmt das Modell sie nie als Eingabe. Aus den Listen lernt es nur, welche Chemikalien ein Labor an einem Ort suchen würde.`,
    figure: (s) => ({ value: s.protocol?.substances_max ?? 0, fmt: count, caption: t`Chemikalien auf der längsten Liste` }),
    alt: () => 'Keine Grafik.',
  },
  {
    id: 'c8', title: 'Kann ein Modell das vorhersagen?',
    text: (s) => t`Unser Modell sagt jede der ${n(s.model.chemicals)} Chemikalien einzeln vorher, aus der Industrie rund um einen Ort, der beprobten Matrix und dem Jahr. Für jede Chemikalie beantwortet es drei Fragen: Würde ein Labor dort sie analysieren, würde es sie nachweisen, und wie viel würde es finden? Eine Probe lehrt das Modell nur die Chemikalien, die ihr Labor analysiert hat. Die Summe der Antworten ergibt, was ein typisches Labor an diesem Ort messen würde. An Orten, die es im Training nie gesehen hat, erklärt diese Summe ${pc(s.model.r2)} der Schwankung. Eine typische Vorhersage liegt um den Faktor ${fx(s.model.typical_factor)} daneben. Ein eigener Schritt entscheidet, ob Labore an einem Ort überhaupt keine PFAS finden würden. Er markiert ${pc(s.model.green_ok)} der Testproben, in denen Labore nichts fanden, als grün, und ${pc(s.model.pfas_ok)} derjenigen mit PFAS als nicht grün. Nur ein Modell, das beides mindestens zu 80 % richtig trifft, wird eingesetzt. Unter diesen gewinnt das mit dem kleinsten Fehler. Auf der Karte markieren volle Zellen Orte, an denen es um mehr als den Faktor ${fx(s.model.typical_factor)} danebenlag.`,
    figure: (s) => ({ value: s.model.r2, fmt: percent, caption: t`erklärte Schwankung` }),
    alt: (s) => `Karte in 10-km-Zellen, eingefärbt nach Stufe, voll dort, wo das Modell um mehr als den Faktor ${factor(s.model.typical_factor)} danebenlag. Das Modell liegt bei ${percent(s.model.level_mismatch_share)} der Testproben bei der Stufe falsch.`,
  },
  {
    id: 'c9', title: 'Jetzt sind Sie dran',
    text: () => { const x = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches ? 'tippen' : 'klicken'; return t`Öffnen Sie die Karte und ${x} Sie irgendwo in Frankreich, um die nächsten PFAS-Quellen und die Erwartung des Modells zu sehen, oder ${x} Sie einen Punkt an, um die Labormessungen zu sehen.`; },
    alt: () => 'Die Karte öffnet sich mit Filtern, Ortsdetails und einem Punkt, den Sie setzen, um das Modell zu fragen.',
  },
];
