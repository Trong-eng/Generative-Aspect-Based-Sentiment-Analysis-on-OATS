import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { DOMAIN_LABELS, MODEL_LABELS, type Domain, type ModelType, type PredictionService } from "../api";
import { FileParseError, MAX_FILE_BYTES, MAX_ROWS, parseReviewFile, type ParsedReviewFile } from "../batch/parseReviewFile";
import { useBatchAnalysis } from "../hooks/useBatchAnalysis";
import { AspectDashboard } from "./AspectDashboard";
import { DomainModelFields } from "./DomainModelFields";

const SAMPLE_FILE = `${import.meta.env.BASE_URL}samples/hotels_reviews_sample.csv`;

async function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });
}

export function BatchTab({ service }: { service: PredictionService }) {
  const { state, start, resume, cancel, reset } = useBatchAnalysis(service);
  const [domain, setDomain] = useState<Domain>("hotels");
  const [modelType, setModelType] = useState<ModelType>("paraphrase");
  const [upload, setUpload] = useState<{ name: string; file?: ParsedReviewFile } | null>(null);
  const [loading, setLoading] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const activeRead = useRef<AbortController | null>(null);
  const ids = { file: useId(), hint: useId(), error: useId() };
  const running = state.status === "running";
  const parsed = upload?.file;
  const busy = running || loading;
  const needsGasFile = !upload && modelType === "gas";

  useEffect(() => () => activeRead.current?.abort(), []);

  function clearResults() {
    activeRead.current?.abort();
    reset();
    setLoading(false);
    setFileError(null);
  }

  async function handleFile(file: File | undefined) {
    clearResults();
    setUpload(file ? { name: file.name } : null);
    if (!file) return;
    if (file.size > MAX_FILE_BYTES) {
      setFileError(`The file is larger than ${MAX_FILE_BYTES / 1024 / 1024} MB.`);
      return;
    }
    const controller = new AbortController();
    activeRead.current = controller;
    setLoading(true);
    try {
      const text = await readFileText(file);
      if (controller.signal.aborted) return;
      setUpload({ name: file.name, file: parseReviewFile(file.name, text) });
    } catch (error) {
      if (!controller.signal.aborted) {
        setFileError(error instanceof FileParseError ? error.message : "The file could not be read.");
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  function selectDomainDataset(nextDomain: Domain) {
    if (fileInput.current) fileInput.current.value = "";
    clearResults();
    setUpload(null);
    setDomain(nextDomain);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || needsGasFile) return;
    if (upload) {
      if (parsed) start({ file: parsed, domain, modelType });
      return;
    }

    clearResults();
    const controller = new AbortController();
    activeRead.current = controller;
    setLoading(true);
    try {
      const name = `${domain}.jsonl`;
      const response = await fetch(`${import.meta.env.BASE_URL}samples/domains/${name}`, { signal: controller.signal });
      if (!response.ok) throw new Error();
      const text = await response.text();
      if (controller.signal.aborted) return;
      const file = parseReviewFile(name, text);
      if (!file.precomputed || file.issues.length) throw new Error();
      start({ file, domain, modelType });
    } catch {
      if (!controller.signal.aborted) {
        setFileError(`Could not load review predictions for ${MODEL_LABELS[modelType]} on ${DOMAIN_LABELS[domain]}. Select Analyze to try again.`);
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  return (
    <div className="batch-layout">
      <form className="panel predict-form" onSubmit={handleSubmit} noValidate aria-label="Analyze a file of reviews">
        <DomainModelFields
          domain={domain}
          modelType={modelType}
          onDomainChange={selectDomainDataset}
          onModelTypeChange={(nextModel) => {
            clearResults();
            setModelType(nextModel);
          }}
          disabled={running}
          modelDisabled={!!upload && (!parsed || parsed.precomputed)}
        />
        {!upload && (
          <p className="hint">
            {needsGasFile
              ? `Choose a file containing GAS-T5 predictions for ${DOMAIN_LABELS[domain]} to view its reviews.`
              : `Select Analyze to explore the ${DOMAIN_LABELS[domain]} reviews, or choose your own file below.`}
          </p>
        )}
        <div className="field">
          <label htmlFor={ids.file}>Reviews file</label>
          <input
            id={ids.file}
            ref={fileInput}
            type="file"
            accept=".csv,.txt,.jsonl,.json"
            disabled={running}
            aria-describedby={upload && fileError ? `${ids.hint} ${ids.error}` : ids.hint}
            aria-invalid={upload && fileError ? true : undefined}
            onChange={(event) => void handleFile(event.target.files?.[0])}
          />
          <div id={ids.hint} className="hint">
            <p>
              One review per row, up to {MAX_ROWS.toLocaleString()} rows. <strong>.csv</strong> with a{" "}
              <code>text</code> column, <strong>.txt</strong> with one review per line, or <strong>.jsonl</strong>/
              <strong>.json</strong> with <code>text</code>. An optional <code>review_id</code> groups several rows
              (e.g. sentences) into one review.
            </p>
            <p>
              Rows that already contain <code>quadruples</code> (e.g. <code>capstone.predict</code> output) are used
              as-is without calling the model. <a href={SAMPLE_FILE} download>Download a sample file</a>.
            </p>
          </div>
          {upload && (
            <button type="button" className="secondary" disabled={running} onClick={() => selectDomainDataset(domain)}>
              Use {DOMAIN_LABELS[domain]} dataset
            </button>
          )}
          {fileError && (
            <p id={ids.error} className="field-error" role="alert">
              {fileError}
            </p>
          )}
        </div>

        {upload && parsed && (
          <p className="file-summary" data-testid="file-summary">
            <strong>{upload.name}</strong>: {parsed.rows.length} row(s), {parsed.reviewCount} review(s)
            {parsed.precomputed && " — predictions included in the file"}
            {parsed.issues.length > 0 && `, ${parsed.issues.length} row(s) skipped`}
          </p>
        )}
        {parsed && parsed.issues.length > 0 && (
          <details className="issues">
            <summary>Skipped rows</summary>
            <ul>
              {parsed.issues.slice(0, 20).map((issue) => (
                <li key={issue.line}>
                  Line {issue.line}: {issue.message}
                </li>
              ))}
              {parsed.issues.length > 20 && <li>…and {parsed.issues.length - 20} more</li>}
            </ul>
          </details>
        )}

        <div className="button-row">
          <button type="submit" className="primary" disabled={busy || needsGasFile || (!!upload && !parsed)} aria-busy={busy}>
            {busy ? "Analyzing…" : upload ? "Analyze file" : "Analyze"}
          </button>
          {running && (
            <button type="button" className="secondary" onClick={cancel}>
              Cancel
            </button>
          )}
        </div>
      </form>

      <section className="panel results" aria-labelledby="dashboard-heading">
        <h2 id="dashboard-heading">Aspect dashboard</h2>
        <p className="visually-hidden" aria-live="polite" role="status">
          {state.status === "running" && `Analyzing reviews: ${state.done} of ${state.total} rows done.`}
          {state.status === "done" && "Analysis finished. Dashboard updated."}
        </p>

        {state.status === "idle" && (
          <p className="muted">
            {needsGasFile ? "Waiting for a reviews file." : "Select Analyze to see review sentiment by aspect."}
          </p>
        )}

        {state.status === "running" && (
          <div className="progress-block">
            <progress
              max={state.total}
              value={state.done}
              aria-label="Analysis progress"
              aria-valuetext={`${state.done} of ${state.total} rows`}
            />
            <p className="muted">
              {state.done} / {state.total} rows analyzed…
            </p>
          </div>
        )}

        {state.status === "stopped" && (
          <div className="error-box" role="alert">
            <h3>{state.error.kind === "aborted" ? "Analysis cancelled" : "Analysis stopped"}</h3>
            {state.error.kind !== "aborted" && <p>{state.error.message}</p>}
            {state.error.code && <p className="muted">Error code: {state.error.code}</p>}
            <p className="muted">
              {state.done} of {state.total} rows were analyzed before stopping.
            </p>
            <div className="button-row">
              <button type="button" className="secondary" onClick={resume}>
                Resume
              </button>
              <button type="button" className="secondary" onClick={() => start(state.job)}>
                Start over
              </button>
            </div>
          </div>
        )}

        {state.status === "done" && (
          <AspectDashboard
            rows={state.rows}
            domain={state.job.domain}
            modelType={state.job.modelType}
            source={upload ? (state.job.file.precomputed ? "file" : service.mode) : "dataset"}
          />
        )}
      </section>
    </div>
  );
}
