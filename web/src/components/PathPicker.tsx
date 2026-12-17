// Server-side local filesystem picker modal (backed by GET /api/fs/list).
// Allows browsing directories and selecting local files (executables, .gguf,
// .db, binaries, dumps) or folders without browser fake-path limitations.

import { useEffect, useState } from 'react';
import { api, type FsEntry, type FsListResult } from '../api';

export interface PathPickerProps {
  title: string;
  mode: 'file' | 'dir';
  initialPath?: string;
  ext?: string;          // comma-separated extensions, e.g. ".gguf" or ".db,.sqlite"
  extraRoots?: { label: string; path: string }[];
  onSelect: (path: string) => void;
  onClose: () => void;
}

function fmtSize(n: number): string {
  if (!n || n <= 0) return '';
  if (n >= 1e9) return (n / 1e9).toFixed(2) + ' GB';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + ' MB';
  if (n >= 1e3) return (n / 1e3).toFixed(0) + ' KB';
  return n + ' B';
}

export function PathPickerModal({
  title,
  mode,
  initialPath,
  ext,
  extraRoots,
  onSelect,
  onClose,
}: PathPickerProps) {
  const [data, setData] = useState<FsListResult | null>(null);
  const [pathInput, setPathInput] = useState(initialPath ?? '');
  const [filter, setFilter] = useState('');
  const [useExtFilter, setUseExtFilter] = useState(Boolean(ext));
  const [showHidden, setShowHidden] = useState(false);
  const [selected, setSelected] = useState<FsEntry | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');

  const loadDir = async (dirPath: string, hidden = showHidden, applyExt = useExtFilter) => {
    setLoading(true);
    setErr('');
    setSelected(null);
    try {
      const res = await api.fsList(dirPath, {
        dirsOnly: mode === 'dir',
        ext: mode === 'file' && applyExt && ext ? ext : undefined,
        showHidden: hidden,
      });
      setData(res);
      setPathInput(res.path);
    } catch (e: any) {
      setErr(String(e.message ?? e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDir(initialPath ?? '', false, Boolean(ext));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const entries = (data?.entries ?? []).filter((e) =>
    !filter.trim() || e.name.toLowerCase().includes(filter.trim().toLowerCase()),
  );

  const confirm = () => {
    if (mode === 'dir') {
      const target = selected && selected.isDir ? selected.path : data?.path;
      if (target) onSelect(target);
    } else if (selected && !selected.isDir) {
      onSelect(selected.path);
    }
  };

  const shortcuts: { label: string; path: string }[] = [];
  if (data?.home) shortcuts.push({ label: 'Home', path: data.home });
  if (data?.cache) shortcuts.push({ label: 'Kraftwerk cache', path: data.cache });
  for (const r of extraRoots ?? []) {
    if (r.path && !shortcuts.some((s) => s.path === r.path))
      shortcuts.push(r);
  }
  shortcuts.push({ label: '/', path: '/' });

  return (
    <div
      className="modal-back"
      style={{ zIndex: 1100 }}
      onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}
      onKeyDown={(e) => {
        if (e.key === 'Escape') { e.stopPropagation(); onClose(); }
        else e.stopPropagation();
      }}
    >
      <div className="modal" style={{ width: 640, maxWidth: '92vw' }}>
        <h3>{title}</h3>

        {/* Path bar */}
        <div className="row" style={{ gap: 6, marginBottom: 6 }}>
          <button
            className="btn small"
            disabled={!data?.parent || loading}
            title="Parent directory"
            onClick={() => data?.parent && void loadDir(data.parent)}
          >
            ↑ Up
          </button>
          <input
            type="text"
            className="mono"
            value={pathInput}
            onChange={(e) => setPathInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') void loadDir(pathInput); }}
            placeholder="/path/to/directory"
          />
          <button className="btn small" disabled={loading} onClick={() => void loadDir(pathInput)}>
            Go
          </button>
        </div>

        {/* Quick shortcuts + filter controls */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginBottom: 8 }}>
          {shortcuts.map((s) => (
            <button
              key={s.path}
              className="btn small"
              disabled={loading}
              onClick={() => void loadDir(s.path)}
              title={s.path}
            >
              {s.label}
            </button>
          ))}
          <span style={{ flex: 1 }} />
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter…"
            style={{ width: 140 }}
          />
        </div>

        <div style={{ display: 'flex', gap: 14, alignItems: 'center', fontSize: 12, marginBottom: 6, color: 'var(--fg-dim)' }}>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={showHidden}
              onChange={(e) => {
                const next = e.target.checked;
                setShowHidden(next);
                void loadDir(data?.path ?? pathInput, next, useExtFilter);
              }}
            />
            Show hidden
          </label>
          {mode === 'file' && ext && (
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={useExtFilter}
                onChange={(e) => {
                  const next = e.target.checked;
                  setUseExtFilter(next);
                  void loadDir(data?.path ?? pathInput, showHidden, next);
                }}
              />
              Only {ext}
            </label>
          )}
          <span style={{ flex: 1 }} />
          <span>{entries.length} item{entries.length === 1 ? '' : 's'}{data?.truncated ? ' (truncated)' : ''}</span>
        </div>

        {err && <div className="error-box" style={{ marginBottom: 6 }}>{err}</div>}

        {/* Directory listing */}
        <div
          style={{
            height: 300,
            overflow: 'auto',
            border: '1px solid var(--border)',
            borderRadius: 4,
            background: 'var(--bg-alt)',
            fontFamily: 'var(--font-mono)',
            fontSize: 12,
          }}
        >
          {loading && (
            <div className="progress" style={{ padding: 12 }}>
              <div className="spinner" /> Reading directory…
            </div>
          )}
          {!loading && entries.length === 0 && (
            <div style={{ padding: 12, color: 'var(--fg-dim)' }}>
              Empty directory{useExtFilter && ext ? ` (matching ${ext})` : ''}.
            </div>
          )}
          {!loading && entries.map((e) => {
            const isSel = selected?.path === e.path;
            return (
              <div
                key={e.path}
                onClick={() => setSelected(e)}
                onDoubleClick={() => {
                  if (e.isDir) void loadDir(e.path);
                  else if (mode === 'file') onSelect(e.path);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '4px 8px',
                  cursor: 'pointer',
                  userSelect: 'none',
                  background: isSel ? 'var(--accent, #264f78)' : 'transparent',
                  color: isSel ? '#fff' : 'inherit',
                  borderBottom: '1px solid var(--border-subtle, rgba(128,128,128,0.12))',
                }}
                title={e.path}
              >
                <span style={{ width: 18, textAlign: 'center', opacity: 0.85 }}>
                  {e.isDir ? '▸' : e.isExec ? '⚙' : '·'}
                </span>
                <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontWeight: e.isDir ? 600 : 400 }}>
                  {e.name}{e.isDir ? '/' : ''}
                </span>
                {!e.isDir && e.isExec && (
                  <span style={{ fontSize: 10, padding: '0 4px', borderRadius: 3, border: '1px solid currentColor', opacity: 0.7 }}>
                    exec
                  </span>
                )}
                {!e.isDir && (
                  <span style={{ opacity: 0.7, fontSize: 11, minWidth: 64, textAlign: 'right' }}>
                    {fmtSize(e.size)}
                  </span>
                )}
              </div>
            );
          })}
        </div>

        <div className="hint" style={{ marginTop: 6 }}>
          {mode === 'dir'
            ? 'Double-click a folder to enter it, or click "Select folder" to pick the current/highlighted folder.'
            : 'Double-click a folder to enter it, or double-click a file to select it.'}
        </div>

        <div className="actions" style={{ marginTop: 10 }}>
          <button className="btn" onClick={onClose}>Cancel</button>
          <button
            className="btn primary"
            disabled={mode === 'file' ? !(selected && !selected.isDir) : !data?.path}
            onClick={confirm}
          >
            {mode === 'dir'
              ? (selected && selected.isDir ? `Select "${selected.name}"` : 'Select this folder')
              : 'Select file'}
          </button>
        </div>
      </div>
    </div>
  );
}
