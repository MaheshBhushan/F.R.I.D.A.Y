// Model test for friday.memory.Memory: remember / turn / forget / consolidate
// in seeded orders against the real SQLite store (via memory_worker.py).
// Run: cd tests/tear && bunx tear test memory.tear.ts --runs 300
import { assert, choice, host, knownBug, test, type Choice } from "@anomaly/tear/mbt";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "../..");
const PY = resolve(ROOT, ".venv/bin/python");

type WorkerReply = { ok: true; result: unknown } | { ok: false; error: string };

class Worker {
  proc: ChildProcessWithoutNullStreams;
  waiting: ((r: WorkerReply) => void)[] = [];
  constructor() {
    this.proc = spawn(PY, [resolve(import.meta.dir, "memory_worker.py")], { cwd: ROOT });
    createInterface({ input: this.proc.stdout }).on("line", (l) => this.waiting.shift()!(JSON.parse(l) as WorkerReply));
  }
  call<T>(req: object): Promise<T> {
    const { promise, resolve: res, reject } = Promise.withResolvers<T>();
    this.waiting.push((r) => (r.ok ? res(r.result as T) : reject(new Error(r.error))));
    this.proc.stdin.write(JSON.stringify(req) + "\n");
    return promise;
  }
}
let worker: Worker | undefined;

type Act =
  | { op: "remember"; text: string; project: string; importance: number }
  | { op: "turn"; text: string; project: string }
  | { op: "forget"; id: number; note: string | null }
  | { op: "consolidate"; summary: string };
type Row = { id: number; kind: string; project: string; text: string; superseded_by: number | null };
interface Snap { rows: Row[]; facts: number[] }
interface State { t: number }

const TEXTS = ["likes tea", "uses vim", "lives in Cham"];
const PROJECTS = ["", "friday"];

const mem = host<Worker, Act & { t: number }, number | null, Snap>({
  open: async () => {
    worker ??= new Worker();
    await worker.call({ op: "open" });
    return worker;
  },
  act: (w, a) => w.call(a),
  observe: (w) => w.call({ op: "observe" }),
});

export default test<Act, State, { mem: typeof mem }>({
  id: "friday-memory",
  maxSteps: 12,
  hosts: { mem },
  state: () => ({ t: 1000 }),
  choices(w): Choice<Act>[] {
    const out: Choice<Act>[] = [];
    for (const text of TEXTS) for (const project of PROJECTS) {
      out.push(choice<Act>({ op: "remember", text, project, importance: 0.5 }));
      out.push(choice<Act>({ op: "turn", text, project }));
    }
    for (const r of w.snapshots.mem?.rows ?? []) {
      out.push(choice<Act>({ op: "forget", id: r.id, note: null }, 2));
      for (const note of TEXTS) out.push(choice<Act>({ op: "forget", id: r.id, note }));
    }
    out.push(choice<Act>({ op: "consolidate", summary: "summary of turns" }, 2));
    return out;
  },
  act(w, a) {
    w.state.t += 100; // past the 60 s episodic dedupe window
    w.hosts.mem.send({ ...a, t: w.state.t });
  },
  reply(w, sent, reply) {
    const a = sent.action as Act;
    const rows = w.snapshots.mem.rows;
    const byId = new Map(rows.map((r) => [r.id, r]));
    if (a.op === "remember") {
      const r = byId.get(reply as number);
      assert(!!r && r.kind === "semantic" && r.superseded_by === null && r.text === a.text,
        "remember-row-live", `remember returned ${reply}: ${JSON.stringify(r)}`);
    }
    if (a.op === "forget" && reply !== null && a.note !== null) {
      // forget(id, note) where note equals the row's own text: record()
      // dedupes to the row itself, which is then retired, so the fact is lost.
      if (reply === a.id) knownBug("forget-note-dedupes-to-self");
      const r = byId.get(reply as number);
      assert(!!r && r.kind !== "retired" && r.superseded_by === null && r.text === a.note,
        "forget-correction-live", `forget(${a.id}, ${JSON.stringify(a.note)}) -> ${reply}: ${JSON.stringify(r)}`);
    }
  },
  check(w) {
    const rows = w.snapshots.mem.rows;
    const byId = new Map(rows.map((r) => [r.id, r]));
    for (const r of rows) {
      // forget() without a note retires a row pointing at itself by design.
      assert(r.kind === "retired" || r.superseded_by !== r.id, "no-self-supersede", JSON.stringify(r));
      if (r.superseded_by !== null && r.kind !== "retired") {
        const s = byId.get(r.superseded_by);
        // Forgetting a summary leaves its folded turns pointing at a retired
        // row: out of retrieve() and of every future consolidation.
        if (s?.kind === "retired") knownBug("forgotten-summary-orphans-turns");
        assert(!!s && s.kind !== "retired", "superseder-live",
          `row ${r.id} folded into ${r.superseded_by}, which is ${JSON.stringify(s)}`);
      }
    }
    const live = rows.filter((r) => r.superseded_by === null && (r.kind === "semantic" || r.kind === "procedural"));
    const keys = live.map((r) => `${r.kind}|${r.project}|${r.text}`);
    assert(new Set(keys).size === keys.length, "facts-unique", keys.join(", "));
  },
});
