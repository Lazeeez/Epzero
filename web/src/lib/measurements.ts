export const datasets = [
  { id: "coco-nomic-768-normalized", name: "COCO", size: "282,360 normalized 768-dimensional vectors" },
  { id: "gist-960-euclidean", name: "GIST", size: "1,000,000 Euclidean 960-dimensional vectors" },
  { id: "gooaq-distilroberta-768-normalized", name: "GooAQ", size: "1,475,024 normalized 768-dimensional vectors" },
  { id: "fashion", name: "Fashion-MNIST", size: "60,000 Euclidean 784-dimensional vectors" },
];
const names: Record<string, string> = {
  "oss/epzero-at-k": "OSS auto",
  "pro/epzero-at-k": "Pro auto",
  "pro/epzero-auto-sah4-half": "Pro SAH4-half",
  "common/glass": "Glass",
  "common/glass-sq4": "Glass SQ4",
  "common/hnswlib": "hnswlib",
  "common/faiss-hnsw": "FAISS HNSW",
};
export type Row = { dataset: string; p99: number; k: number; name: string; floor: number; builds: number; qps: number; recall: number; seconds: number; range: number[] };
// This export contains only unquoted identifiers and numeric fields.
export async function load(group: "server" | "fashion"): Promise<Row[]> {
  const server = group === "server";
  const response = await fetch("/benchmarks/" + group + "-130-140-summary.csv");
  if (!response.ok) throw new Error();
  const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
  if (header !== (server ? "dataset," : "") + "k,edition,method,recall_floor,builds,qps0,qps1,qps2,median_qps,median_recall,median_p99_ms,median_build_s" || lines.length !== (server ? 168 : 56)) throw new Error();
  const keys = new Set<string>();
  return lines.map(line => {
    const fields = line.split(",");
    const id = server ? fields.shift() : "fashion";
    if (!id || !datasets.some(d => d.id === id) || (server && id === "fashion")) throw new Error();
    const [depth,edition,method,target,n,q0,q1,q2,median,recall,p99,seconds] = fields;
    const name = names[edition + "/" + method];
    const key = [id,depth,name,target].join("/");
    const range = [q0,q1,q2].map(Number);
    if (fields.length !== 12 || !name || keys.has(key) || ![10,100].includes(+depth) ||
        ![0.9,0.95,0.98,0.99].includes(+target) || ![0,1,2,3].includes(+n) ||
        (+n === 3 && (![...range,+median,+seconds,+p99].every(v => v > 0 && Number.isFinite(v)) ||
        !(+recall >= +target && +recall <= 1)))) throw new Error();
    keys.add(key);
    return { dataset: id, p99: +p99, k: +depth, name, floor: +target, builds: +n, qps: +n === 3 ? +median : 0,
      recall: +recall, seconds: +seconds, range };
  });
}
