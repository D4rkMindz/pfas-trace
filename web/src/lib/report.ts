export interface ReportInput { lat: number; lon: number; matrix: string; year: number; value: string; low: string; high: string; version: string }

/** Prefilled GitHub issue for a wrong what-if prediction; coordinates rounded to 3 decimals, no personal data. */
export function reportUrl(r: ReportInput): string {
  const lat = r.lat.toFixed(3), lon = r.lon.toFixed(3);
  const body = [`Place: ${lat}, ${lon}`, `Matrix: ${r.matrix}`, `Year: ${r.year}`, `Predicted: ${r.value} (80% interval ${r.low} to ${r.high})`, `Model version: ${r.version}`, '', 'What is wrong?', ''].join('\n');
  const q = new URLSearchParams({ title: `Wrong prediction near ${lat}, ${lon}`, body });
  return `https://github.com/D4rkMindz/pfas-trace/issues/new?${q}`;
}
