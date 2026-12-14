import { useEffect, useRef, useState } from 'react';
import { api, type DebugCandidate, type DebugInfo, type DebugLoadProgress } from '../api';
import { getState, setState, setStatus, userTypesChanged } from '../store';
import { Modal } from './Dialogs';

const close = () => setState({ dialog: null });
const mb = (n: number) => (n / 1048576).toFixed(n < 10485760 ? 1 : 0) + ' MB';

/** Keeps the session's copy (status bar) in step with the server's. */
function updateSession(d: DebugInfo) {
  const s = getState().session;
  if (s) setState({ session: { ...s, debugInfo: d } });
}

/** Debug info (docs/debuginfo-design.md): where the binary's PDB or DWARF
 *  is, every file looked at, and Load / Not now / Choose file. Opened once
 *  per project for a PE that names a PDB, from the status bar, the toolbar
 *  and ?dialog=debuginfo. Loading refreshes names, functions and the lift. */
export function DebugInfoDialog() {
  const [info, setInfo] = useState<DebugInfo | null>(null);
  const [path, setPath] = useState('');
  const [checked, setChecked] = useState<DebugCandidate | null>(null);
  const [err, setErr] = useState('');
  const [over, setOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    api.debugInfo().then((d) => { setInfo(d); updateSession(d); })
      .catch((e: any) => setErr(String(e.message ?? e)));
  }, []);

  const decline = async () => {
    try { updateSession(await api.declineDebugInfo()); close(); }
    catch (e: any) { setErr(String(e.message ?? e)); }
  };
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<DebugLoadProgress | null>(null);
  const run = async (f: () => Promise<DebugInfo>, done: string) => {
    setBusy(true);
    setProgress(null);
    try {
      const d = await f();
      setInfo(d); updateSession(d); setErr('');
      await userTypesChanged();
      setStatus(done + (d.loaded ? `: ${d.loaded.functions} functions, ${d.loaded.globals} globals` : ''));
    } catch (e: any) {
      setErr(String(e.message ?? e));
      api.debugInfo().then((d) => { setInfo(d); updateSession(d); }).catch(() => {});
    }
    finally { setBusy(false); setProgress(null); }
  };
  const load = (p?: string, force?: boolean) => run(() => api.loadDebugInfo(p, force, setProgress), 'Debug info loaded');
  const unload = () => run(() => api.unloadDebugInfo(), 'Debug info unloaded');
  const download = () => run(() => api.downloadDebugInfo(setProgress), 'Debug info downloaded');
  const check = async () => {
    if (!path.trim()) return;
    try { setChecked(await api.checkDebugFile(path.trim())); setErr(''); }
    catch (e: any) { setChecked(null); setErr(String(e.message ?? e)); }
  };
  const pickFile = async (f: File) => {
    setBusy(true);
    setErr('');
    try {
      const c = await api.uploadDebugFile(f);
      setPath(c.path);
      setChecked(c);
      if (c.matches) {
        setBusy(false);
        await load(c.path, false);
        return;
      }
    } catch (e: any) {
      setChecked(null);
      setErr(String(e.message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const name = getState().session?.name ?? 'The binary';
  const pdb = info?.kind === 'pdb';
  let summary = '';
  if (info) {
    if (info.kind === 'none') summary = info.state === 'off' ? 'Debug info is turned off (--debug-info=off).' : `${name} names no debug info.`;
    else if (pdb) summary = `${name} was built with debug info: ${info.name} (GUID ${info.guid}, age ${info.age}).`;
    else if (info.inBinary) summary = `${name} has DWARF debug info in the file.`;
    else {
      const ids = [info.buildId && `build id ${info.buildId}`, info.debugLink && `debuglink ${info.debugLink}`,
                   info.uuid && `UUID ${info.uuid}`].filter(Boolean).join(', ');
      summary = `${name} has its DWARF debug info in a separate file${ids ? ` (${ids})` : ''}.`;
    }
  }
  const canDownload = !!info?.downloads?.length && !info.source && info.state !== 'loaded';
  const servers = (info?.downloadServers ?? []).join(' or ') || 'symbol server';
  const stateText: Record<string, string> = {
    available: 'Found a matching file; not loaded.',
    missing: 'No matching file found.',
    declined: 'Not loaded (you said not now for this project).',
    loaded: 'Loaded.',
  };

  return (
    <Modal title="Debug info" onClose={close}>
      {!info && !err && <div className="hint">Looking…</div>}
      {info && <>
        <div>{summary}</div>
        {info.kind !== 'none' && <div className="hint">{stateText[info.state] ?? info.state}{info.source && info.state !== 'loaded' ? ` ${info.source}` : ''}</div>}
        {info.error && <div className="error-box">Loading failed: {info.error}</div>}
        {info.loaded && <div className="hint">{info.loaded.source}: {info.loaded.functions} functions, {info.loaded.globals} globals{info.loaded.cached ? ' (from the project\'s cache)' : ''}</div>}
        {canDownload && !busy && <div className="hint" style={{ marginTop: 8 }}>
          Not found locally. {info.name ?? 'The debug file'} can be downloaded from the {servers}
          {info.cacheDir ? <> and kept in the cache <span className="mono">{info.cacheDir}</span>, where it is found next time</> : null}.
          Only the file name and its {pdb ? 'GUID' : 'build id'} are sent.
        </div>}
        {busy && progress && <div className="hint">
          {progress.phase.startsWith('downloading') ? 'Downloading' : 'Loading'}: {progress.phase.startsWith('downloading') ? progress.phase.slice(12) : progress.phase}
          {progress.phase.startsWith('downloading')
            ? (progress.current ? ` ${mb(progress.current)}${progress.total ? ` / ${mb(progress.total)}` : ''}` : '')
            : progress.total ? ` ${progress.current} / ${progress.total}` : ''} ({progress.elapsed.toFixed(1)} s){' '}
          <button className="btn" onClick={() => api.cancelDebugLoad()}>Cancel</button>
        </div>}
        {info.loaded && info.loaded.warnings.length > 0 && <div className="error-box">{info.loaded.warnings.join('\n')}</div>}
        {info.found.length > 0 && <>
          <div className="hint" style={{ marginTop: 8 }}>Where it looked</div>
          <div className="applied-types mono">
            {info.found.map((c) => (
              <div key={c.path} className="applied-row">
                <span title={c.path}>{c.path}</span>
                <span>{c.matches ? 'matches' : c.note}</span>
              </div>))}
          </div>
        </>}
        {info.kind !== 'none' && <>
          <div className="row" style={{ marginTop: 8 }}>
            <label>Choose file</label>
            <input type="text" className="mono" value={path} placeholder={pdb ? '/path/to/x.pdb' : '/path/to/x.debug'}
                   onChange={(e) => { setPath(e.target.value); setChecked(null); }}
                   onKeyDown={(e) => { if (e.key === 'Enter') void check(); }} />
            <button className="btn" onClick={check} disabled={!path.trim() || busy}>Check</button>
            <button className="btn" onClick={() => fileInput.current?.click()} disabled={busy}>Browse…</button>
            <input ref={fileInput} type="file" hidden accept={pdb ? '.pdb,.pd_' : '.debug,.dbg,.dSYM,.pdb'}
                   onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) void pickFile(f); }} />
          </div>
          <div className={'dropzone' + (over ? ' over' : '')}
               style={{ marginTop: 6, padding: '8px 10px' }}
               onClick={() => !busy && fileInput.current?.click()}
               onDragOver={(e) => { e.preventDefault(); setOver(true); }}
               onDragLeave={() => setOver(false)}
               onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f && !busy) void pickFile(f); }}>
            …or drop a {pdb ? '.pdb' : 'debug'} file here / click to browse
          </div>
          {checked && <div className={checked.matches ? 'hint' : 'error-box'}>{checked.path}: {checked.matches ? 'matches' : checked.note}
            {' '}<button className="btn" disabled={busy} onClick={() => load(checked.path, !checked.matches)}
                         title={checked.matches ? 'Load this file' : 'Types are often still right, addresses may not be'}>
              {checked.matches ? 'Load this file' : 'Load anyway'}</button></div>}
        </>}
      </>}
      {err && <div className="error-box">{err}</div>}
      <div className="actions">
        {info && info.kind !== 'none' && info.state !== 'declined' && info.state !== 'loaded' &&
          <button className="btn" onClick={decline} title="Don't ask again for this project">Not now</button>}
        <span style={{ flex: 1 }} />
        <button className="btn" onClick={close}>Close</button>
        {canDownload &&
          <button className="btn primary" disabled={busy} onClick={download}
                  title={`Fetch it from ${info!.downloads!.join(' or ')} (a network download)`}>
            {busy ? 'Downloading…' : `Download from ${servers}`}</button>}
        {info?.state === 'loaded'
          ? <><button className="btn" disabled={busy} onClick={() => load(info.loaded?.path)} title="Read the file again">Reload</button>
              <button className="btn" disabled={busy} onClick={unload} title="Drop names and starts from debug info; kept for this project">Unload</button></>
          : !canDownload && <button className="btn primary" disabled={busy || !info?.source} onClick={() => load()}
                    title={info?.source ? `Load ${info.source}` : 'No matching file found: choose one'}>{busy ? 'Loading…' : 'Load'}</button>}
      </div>
    </Modal>
  );
}
