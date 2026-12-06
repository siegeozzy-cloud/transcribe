import { baseName } from "../api";
import type { Progress } from "../types";
import type { Settings } from "./NewTranscription";
import { ProgressView } from "./ProgressView";

export interface QueueItem {
  key: number;
  path: string;
  settings: Settings;
  status: "waiting" | "running" | "done" | "failed" | "cancelled";
  error?: string;
  transcriptId?: number;
  title?: string;
  warnings?: string[];
}

const LABEL: Record<QueueItem["status"], string> = {
  waiting: "Waiting",
  running: "Transcribing",
  done: "Done",
  failed: "Failed",
  cancelled: "Cancelled",
};

export function QueueView({ queue, job, onCancel, onCancelAll, onRemove, onOpen, onAddMore, onClear }: {
  queue: QueueItem[];
  job: { file: string; progress: Progress; cancelling: boolean } | null;
  onCancel: () => void;
  onCancelAll: () => void;
  onRemove: (key: number) => void;
  onOpen: (item: QueueItem) => void;
  onAddMore: () => void;
  onClear: () => void;
}) {
  const waiting = queue.filter((i) => i.status === "waiting").length;
  const done = queue.filter((i) => i.status === "done").length;
  const idle = !job && waiting === 0;

  return (
    <div className="queue-view">
      {job && (
        <ProgressView
          progress={job.progress}
          fileName={queue.length > 1 ? `${baseName(job.file)} (${queue.findIndex((i) => i.status === "running") + 1} of ${queue.length})` : baseName(job.file)}
          onCancel={onCancel}
          cancelling={job.cancelling}
        />
      )}
      {idle && (
        <h2 className="queue-done">
          Finished {done} of {queue.length} {queue.length === 1 ? "file" : "files"}
        </h2>
      )}
      {(queue.length > 1 || idle) && (
        <>
          <ul className="queue">
            {queue.map((i) => (
              <li key={i.key} className={i.status}>
                <span className={`q-status ${i.status}`}>{LABEL[i.status]}</span>
                <span className="q-name" title={i.path}>
                  {i.title ?? baseName(i.path)}
                  {i.error && <span className="q-error">{i.error}</span>}
                </span>
                {i.status === "done" && (
                  <button onClick={() => onOpen(i)}>Open</button>
                )}
                {i.status === "waiting" && (
                  <button className="link" onClick={() => onRemove(i.key)} aria-label={`Remove ${baseName(i.path)}`}>
                    ✕
                  </button>
                )}
              </li>
            ))}
          </ul>
          <div className="row">
            <button onClick={onAddMore}>Add files…</button>
            {waiting > 0 && <button onClick={onCancelAll}>Cancel all</button>}
            {idle && <button onClick={onClear}>Clear list</button>}
          </div>
        </>
      )}
    </div>
  );
}
