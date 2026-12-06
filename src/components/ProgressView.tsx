import type { Progress } from "../types";

type Step = { label: string; state: "todo" | "active" | "done"; percent?: number };

export function ProgressView({ progress, fileName, onCancel, cancelling }: {
  progress: Progress;
  fileName: string;
  onCancel: () => void;
  cancelling: boolean;
}) {
  const order = ["preparing", "decoding", "transcribing", "speakers", "voices", "done"];
  const at = order.indexOf(progress.stage);
  const stepState = (i: number): Step["state"] => (at > i ? "done" : at === i ? "active" : "todo");
  const withSpeakers = progress.speakers >= 0;

  const steps: Step[] = [
    {
      label: progress.stage === "preparing" && progress.percent > 0 ? "Downloading speaker models (first run only)" : "Preparing",
      state: stepState(0),
      percent: progress.stage === "preparing" ? progress.percent : undefined,
    },
    { label: "Reading audio", state: stepState(1) },
    {
      label: "Transcribing",
      state: progress.transcribe >= 100 ? "done" : at >= 2 ? "active" : "todo",
      percent: at >= 2 ? progress.transcribe : undefined,
    },
  ];
  if (withSpeakers) {
    // speaker detection runs alongside transcription
    steps.push({
      label: "Detecting speakers",
      state: progress.speakers >= 100 ? "done" : at >= 2 ? "active" : "todo",
      percent: at >= 2 ? progress.speakers : undefined,
    });
    steps.push({ label: "Recognizing known voices", state: stepState(4) });
  }

  return (
    <div className="progress">
      <h2>{fileName}</h2>
      <ol className="steps">
        {steps.map((s) => (
          <li key={s.label} className={s.state}>
            <span className="dot" />
            <div className="step-body">
              <div className="step-label">
                {s.label}
                {s.percent !== undefined && s.state !== "todo" && <span className="muted"> {s.percent}%</span>}
              </div>
              {s.percent !== undefined && s.state === "active" && (
                <div className="bar">
                  <div style={{ width: `${Math.max(2, s.percent)}%` }} />
                </div>
              )}
            </div>
          </li>
        ))}
      </ol>
      <button onClick={onCancel} disabled={cancelling}>
        {cancelling ? "Stopping…" : "Cancel"}
      </button>
    </div>
  );
}
