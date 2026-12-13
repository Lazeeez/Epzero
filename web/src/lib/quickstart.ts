import { OSS_VERSION } from "./releases";

export const install = `python -m pip install "epzero==${OSS_VERSION}"`;
export const steps = [
  {
    title: "Prepare vectors",
    text: "This example generates 10,000 sample vectors so you can try it without a model. For your app, replace them with embeddings and keep the record ID for each row.",
    code: `import epzero
import numpy as np

rng = np.random.default_rng(42)
vectors = rng.standard_normal(
    (10000, 128), dtype=np.float32
)
queries = rng.standard_normal(
    (10, 128), dtype=np.float32
)`,
  },
  {
    title: "Build the index",
    text: "Epzero chooses compression and search settings for your data and CPU. A recall target is a calibration goal. Check it on representative queries the index hasn’t seen.",
    code: `index = epzero.build(vectors, metric="cosine", recall=0.95)`,
  },
  {
    title: "Find matches",
    text: "For each query you get ten row labels and their distances. Look up those rows in your original records to show a passage, product or recommendation.",
    code: `labels, distances = index.search(queries, k=10)
print(labels[0])`,
  },
];
export const program = steps.map(step => step.code).join("\n\n");
