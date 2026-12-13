// Loaded on the first example click. This is an exact cosine scan over a
// curated sample, separate from HNSW and from the published CPU measurements.
import sample from "./preview-sample.json";
import examples from "./example-vectors.json";

function bytes(value: string) {
  return Uint8Array.from(atob(value), c => c.charCodeAt(0)).buffer;
}

const photos = sample.map(({ vector, ...photo }) => {
  const codes = new Int8Array(bytes(vector));
  const length = Math.hypot(...codes);
  return { ...photo, unit: Float32Array.from(codes, x => x / length) };
});

export function rank(query: string) {
  const text = new Float32Array(bytes(examples[query as keyof typeof examples]));
  const norm = Math.hypot(...text);
  return photos.map(({ unit, ...photo }) => ({
    ...photo,
    score: unit.reduce((dot, x, i) => dot + x * text[i], 0) / norm,
  })).sort((a, b) => b.score - a.score).slice(0, 3);
}
