// CVE & OSS Libraries pane:
//   - CVE Check: fetches OSV advisory & fix commit, locates changed functions
//     (by symbol, string xrefs, or OssIndex + Model B), and checks lifted code
//     with Z3 guard proofs (lib/Service/CVE.cpp).
//   - OSS Libraries: identifies statically linked / stripped open-source
//     libraries, versions, and function names via local oss-index.db + optional
//     Model B semantic embeddings (lib/Service/OssIndex.cpp).
import { useRef, useState } from 'react';
import { api, big } from '../api';
import {
  navigate, openFunction, refreshAnnotations, refreshFunctions,
  setCveResult, setState, setStatus, useStore,
} from '../store';

const verdictColor = (v: string) =>
  /^(likely )?patched/.test(v) ? 'var(--ok)'
  : v.includes('vulnerable') ? 'var(--danger)'
  : 'var(--warn)';

export function CvePane() {
  const session = useStore((s) => s.session);
  const modelsStatus = useStore((s) => s.modelsStatus);
  const ossReport = useStore((s) => s.ossReport);
  const [mode, setMode] = useState<'cve' | 'oss'>('cve');

  // CVE Check state
  const [id, setId] = useState('');
  const [advisory, setAdvisory] = useState('');
  const [patch, setPatch] = useState('');
  const [advisoryFile, setAdvisoryFile] = useState<{ name: string; text: string } | null>(null);
  const [patchFile, setPatchFile] = useState<{ name: string; text: string } | null>(null);
  const advisoryInput = useRef<HTMLInputElement>(null);
  const patchInput = useRef<HTMLInputElement>(null);
  const pick = async (f: File | undefined, set: (v: { name: string; text: string } | null) => void) => {
    if (!f) return;
    if (f.size > 4 << 20) { setError(f.name + ': over 4 MB'); return; }
    set({ name: f.name, text: await f.text() });
  };
  const [local, setLocal] = useState(false);
  const [busyLocal, setBusy] = useState(false);
  const [errorLocal, setError] = useState('');
  const linkError = useStore((s) => s.cveError);
  const result = useStore((s) => s.cve);
  const busy2 = useStore((s) => s.cveBusy);
  const [raw, setRaw] = useState(false);

  // OSS Libraries scan state
  const [ossBusy, setOssBusy] = useState(false);
  const [ossError, setOssError] = useState('');
  const [ossProjects, setOssProjects] = useState('');
  const [useEmb, setUseEmb] = useState(true);
  const [applyNames, setApplyNames] = useState(false);

  const busy = busyLocal || busy2;
  const error = errorLocal || linkError;
  if (!session || session.kind === 'dex')
    return <div className="pane"><div className="empty">Open a binary to check CVEs or identify OSS libraries.</div></div>;

  const runCve = async () => {
    setBusy(true); setError(''); setCveResult(null);
    try {
      const r = await api.cve(local
        ? {
            id,
            ...(advisoryFile ? { advisory_text: advisoryFile.text } : { advisory_file: advisory }),
            ...(patchFile ? { patch_text: patchFile.text } : patch ? { patch_file: patch } : {}),
          }
        : { id: id.trim() });
      setCveResult(r);
    } catch (e: any) {
      setError(String(e.message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const runOss = async () => {
    setOssBusy(true); setOssError('');
    try {
      const r = await api.ossIdentify({
        projects: ossProjects.trim() || undefined,
        use_embeddings: useEmb,
        apply_names: applyNames,
      });
      setState({ ossReport: r });
      if (r.renamed > 0) {
        await Promise.all([refreshAnnotations(), refreshFunctions()]);
        setStatus(`OSS scan applied ${r.renamed} high-confidence function names.`);
      }
    } catch (e: any) {
      setOssError(String(e.message ?? e));
    } finally {
      setOssBusy(false);
    }
  };

  const idxInfo = modelsStatus?.ossIndex;
  const embedLive = !!modelsStatus?.embed.reachable;

  return (
    <div className="pane">
      <div className="pane-header" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="tabs" style={{ marginRight: 6 }}>
          <div className={'tab' + (mode === 'cve' ? ' active' : '')} onClick={() => setMode('cve')}>CVE Check</div>
          <div className={'tab' + (mode === 'oss' ? ' active' : '')} onClick={() => setMode('oss')}>
            OSS Libraries
            {ossReport && ossReport.libraries.length > 0 && (
              <span className="badge badge-ok">{ossReport.libraries.length}</span>
            )}
          </div>
        </div>

        {mode === 'cve' ? (
          <>
            <input type="text" placeholder="CVE-2023-4863" value={id} spellCheck={false}
                   onChange={(e) => setId(e.target.value)}
                   onKeyDown={(e) => { if (e.key === 'Enter' && !busy) void runCve(); }} />
            <button className="btn primary" disabled={busy || (!id.trim() && !(local && (advisory || advisoryFile)))} onClick={() => void runCve()}>
              {busy ? 'Checking…' : 'Check'}
            </button>
            <label title="Use a local OSV advisory and patch instead of fetching them">
              <input type="checkbox" checked={local} onChange={(e) => setLocal(e.target.checked)} /> local files
            </label>
            {local && <>
              <input type="text" readOnly className="file-field" title="Click to choose the OSV advisory (.json)"
                     placeholder="advisory.json (OSV) — click to choose" value={advisoryFile?.name ?? advisory}
                     onClick={() => advisoryInput.current?.click()} />
              <input type="text" readOnly className="file-field" title="Click to choose the fix (.patch / .diff)"
                     placeholder="fix.patch (optional) — click to choose" value={patchFile?.name ?? patch}
                     onClick={() => patchInput.current?.click()} />
              {(advisoryFile || patchFile || advisory || patch) &&
                <button className="btn small" title="Forget the chosen files"
                        onClick={() => { setAdvisoryFile(null); setPatchFile(null); setAdvisory(''); setPatch(''); }}>×</button>}
              <input ref={advisoryInput} type="file" hidden accept=".json,application/json"
                     onChange={(e) => { void pick(e.target.files?.[0], (v) => { setAdvisoryFile(v); setAdvisory(''); }); e.target.value = ''; }} />
              <input ref={patchInput} type="file" hidden accept=".patch,.diff,text/x-patch,text/x-diff,text/plain"
                     onChange={(e) => { void pick(e.target.files?.[0], (v) => { setPatchFile(v); setPatch(''); }); e.target.value = ''; }} />
            </>}
          </>
        ) : (
          <>
            <button className="btn primary" disabled={ossBusy} onClick={() => void runOss()}>
              {ossBusy ? 'Scanning…' : 'Scan OSS libraries'}
            </button>
            <input type="text" placeholder="filter (e.g. zlib,libwebp)" value={ossProjects} spellCheck={false}
                   style={{ width: 170 }}
                   onChange={(e) => setOssProjects(e.target.value)}
                   onKeyDown={(e) => { if (e.key === 'Enter' && !ossBusy) void runOss(); }} />
            <label title="Use Model B semantic embeddings when the local Model B server is running">
              <input type="checkbox" checked={useEmb} onChange={(e) => setUseEmb(e.target.checked)} /> Model B
            </label>
            <label title="Rename matched stripped sub_* functions with score >= 0.85">
              <input type="checkbox" checked={applyNames} onChange={(e) => setApplyNames(e.target.checked)} /> apply names
            </label>
          </>
        )}
        <span style={{ flex: 1 }} />
        <span style={{ fontSize: 11.5, color: 'var(--fg-dim)' }}>
          OSS index:{' '}
          <span style={{ color: idxInfo?.exists ? 'var(--ok)' : 'var(--warn)' }}>
            {idxInfo?.exists ? `${idxInfo.projects ?? 0} libs` : 'none'}
          </span>
          {' · '}Model B:{' '}
          <span style={{ color: embedLive ? 'var(--ok)' : 'var(--fg-dim)' }}>
            {embedLive ? 'live' : 'off'}
          </span>{' '}
          <button className="btn small ghost" onClick={() => setState({ dialog: { kind: 'models' } })}>Models…</button>
        </span>
      </div>

      {/* Mode 1: CVE Check */}
      {mode === 'cve' && (
        <div className="pane-body" style={{ padding: 8 }}>
          {!result && !error && !busy &&
            <div className="empty" style={{ textAlign: 'left' }}>
              Enter a CVE id. Kraftwerk fetches the advisory from OSV (api.osv.dev) and the fix commit's patch
              (GitHub, GitLab, git.kernel.org; only the id and these public URLs leave this machine), finds the
              functions the fix changes (by symbol, string xrefs, or your local <code>oss-index.db</code> + Model B)
              and checks their lifted code with Z3.
            </div>}
          {busy && <div className="progress"><div className="spinner" /> fetching, locating and lifting…</div>}
          {error && <div className="error-box">{error}</div>}
          {result && <>
            <div style={{ marginBottom: 8 }}>
              <span style={{ fontWeight: 700 }}>{result.id}</span>{' '}
              <span style={{ color: verdictColor(result.verdict), fontWeight: 700 }}>{result.verdict}</span>
              <div style={{ color: 'var(--fg-dim)', marginTop: 2 }}>{result.summary}</div>
            </div>
            {result.package?.package && <>
              <div className="xhead">Package</div>
              <div className="xrow mono">
                <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                  {result.package.package}{result.package.source && result.package.source !== result.package.package ? ` (source ${result.package.source})` : ''} {result.package.version} · {result.package.manager}{result.package.distro?.trim() ? ` · ${result.package.distro}` : ''}
                </span>
                {result.package.verdict && <span style={{ color: verdictColor(result.package.verdict) }}>{result.package.verdict} by the distribution</span>}
              </div>
            </>}
            {result.versions.length > 0 && <>
              <div className="xhead">Library version evidence</div>
              {result.versions.map((v, vi) => (
                v.source === 'oss_index' ? (
                  <div key={'oss-' + vi} className="xrow mono">
                    <span className="badge badge-ok" style={{ marginRight: 6 }}>OSS index</span>
                    <span style={{ flex: 1 }}>
                      {v.project} {v.version_range} ({v.matched_functions ?? 0} funcs, conf {(v.confidence ?? 0).toFixed(2)})
                    </span>
                    {v.verdict && <span style={{ color: v.verdict.startsWith('below') ? 'var(--danger)' : 'var(--ok)' }}>{v.verdict}</span>}
                  </div>
                ) : (
                  <div key={v.addr ?? String(vi)} className="xrow link mono" onClick={() => v.addr && navigate(big(v.addr))}>
                    <span className="faddr" style={{ width: 'auto' }}>{v.addr}</span>
                    <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>"{v.text}"</span>
                    {v.verdict && <span style={{ color: v.verdict.startsWith('below') ? 'var(--danger)' : 'var(--ok)' }}>{v.verdict}</span>}
                  </div>
                )
              ))}
            </>}
            {result.hunks.map((h, i) => (
              <div key={i} style={{ marginTop: 8 }}>
                <div className="xhead">{h.file}: {h.function || '?'} · <span style={{ color: verdictColor(h.verdict) }}>{h.verdict}</span></div>
                {h.candidates.length === 0 &&
                  <div className="xrow dim">the changed function was not found in the binary: no location to show
                    {result.verdict.includes('by version') || result.verdict.includes('package data') ? ' (the verdict comes from the version)' : ''}</div>}
                {h.candidates.map((c) => {
                  const seen = new Set<string>();
                  const where = (c.marks ?? [])
                    .filter((m) => m.side !== 'site' && !seen.has(m.addr + m.side) && seen.add(m.addr + m.side))
                    .sort((x, y) => (big(x.addr) < big(y.addr) ? -1 : 1));
                  return (
                    <div key={c.addr} style={{ marginBottom: 6 }}>
                      <div className="xrow link mono" onClick={() => openFunction(big(c.addr))} title={c.found}>
                        <span className="faddr" style={{ width: 'auto' }}>{c.addr}</span>
                        <span className="fname">{c.name}</span>
                        <span style={{ color: verdictColor(c.verdict) }}>{c.verdict}</span>
                        <button className="btn small" onClick={(e) => { e.stopPropagation(); openFunction(big(c.addr)); }}>Open</button>
                      </div>
                      <div style={{ paddingLeft: 16, fontSize: 12, color: 'var(--fg-dim)' }}>
                        {c.found}
                        {c.fix.length > 0 && <div style={{ color: 'var(--ok)' }}>fix present: {c.fix.join(', ')}</div>}
                        {c.vulnerable.length > 0 && <div style={{ color: 'var(--danger)' }}>vulnerable code present: {c.vulnerable.join(', ')}</div>}
                      </div>
                      {where.length > 0 && <div style={{ paddingLeft: 16, marginTop: 2 }}>
                        <div style={{ fontSize: 12, color: 'var(--fg-dim)' }}>where it matches (click to go there):</div>
                        {where.map((m) => (
                          <div key={m.addr + m.side} className="xrow link mono" onClick={() => navigate(big(m.addr))} title={m.what}>
                            <span className={'cve-bubble ' + m.side}>CVE</span>
                            <span className="faddr" style={{ width: 'auto' }}>{m.addr}</span>
                            <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', fontSize: 12 }}>{m.what}</span>
                          </div>
                        ))}
                      </div>}
                    </div>
                  );
                })}
              </div>
            ))}
            <div style={{ marginTop: 10, display: 'flex', gap: 6, alignItems: 'center' }}>
              <button className="btn small" onClick={() => setRaw(!raw)}>{raw ? 'Hide' : 'Show'} the full report</button>
              <button className="btn small" onClick={() => setCveResult(null)} title="Remove the CVE markers from the listing and the code views">Clear markers</button>
              <span style={{ color: 'var(--fg-dim)', fontSize: 12 }}>
                <span className="cve-bubble fix">CVE</span> fix present · <span className="cve-bubble vulnerable">CVE</span> vulnerable code · <span className="cve-bubble site">CVE</span> changed by the fix
              </span>
            </div>
            {raw && <pre className="mono" style={{ whiteSpace: 'pre-wrap' }}>{result.text}</pre>}
          </>}
        </div>
      )}

      {/* Mode 2: OSS Libraries Scanner */}
      {mode === 'oss' && (
        <div className="pane-body" style={{ padding: 8 }}>
          {!ossReport && !ossError && !ossBusy && (
            <div className="empty" style={{ textAlign: 'left' }}>
              Scan stripped functions against your local <code>oss-index.db</code> to spot statically linked
              open-source libraries, pinpoint older versions directly, and optionally rename matched functions.
              Start <b>Model B</b> in <b>Models…</b> to enable semantic cross-compiler / cross-optimization matching.
            </div>
          )}
          {ossBusy && <div className="progress"><div className="spinner" /> lifting and matching functions against OSS index…</div>}
          {ossError && <div className="error-box">{ossError}</div>}
          {ossReport && (
            <>
              <div style={{ marginBottom: 8, fontSize: 12, color: 'var(--fg-dim)' }}>
                Scanned <b>{ossReport.scanned_functions}</b> functions · <b>{ossReport.functions.length}</b> matched
                {' · '}mode: <b>{ossReport.used_embeddings ? 'Tier 1 + Model B embeddings' : 'Tier 1 structural (offline)'}</b>
                {ossReport.renamed > 0 && <span style={{ color: 'var(--ok)' }}> · renamed {ossReport.renamed} functions</span>}
              </div>

              <div className="xhead">Detected libraries</div>
              {ossReport.libraries.length === 0 ? (
                <div className="xrow dim">No indexed OSS libraries matched.</div>
              ) : (
                ossReport.libraries.map((lib) => (
                  <div key={lib.project} className="xrow mono">
                    <span style={{ fontWeight: 700, minWidth: 110 }}>{lib.project}</span>
                    <span style={{ color: 'var(--ok)', fontWeight: 600, minWidth: 90 }}>{lib.version_range || '?'}</span>
                    <span style={{ flex: 1, color: 'var(--fg-dim)' }}>
                      conf {lib.confidence.toFixed(2)} · {lib.matched_functions} funcs
                      {lib.discriminating_functions > 0 ? ` · ${lib.discriminating_functions} version-discriminating` : ''}
                    </span>
                  </div>
                ))
              )}

              {ossReport.functions.length > 0 && (
                <>
                  <div className="xhead" style={{ marginTop: 10 }}>Matched functions ({ossReport.functions.length})</div>
                  {ossReport.functions.slice(0, 200).map((fn) => (
                    <div key={fn.addr + fn.name} className="xrow link mono" onClick={() => openFunction(big(fn.addr))}>
                      <span className="faddr" style={{ width: 'auto' }}>{fn.addr}</span>
                      <span className="fname">{fn.project}::{fn.name}</span>
                      <span style={{ color: 'var(--fg-dim)', fontSize: 11.5 }}>
                        {fn.score.toFixed(2)} {fn.method}
                        {fn.versions.length > 0 ? ` · ${fn.versions.join(',')}` : ''}
                      </span>
                    </div>
                  ))}
                  {ossReport.functions.length > 200 && (
                    <div className="xrow dim">… ({ossReport.functions.length - 200} more)</div>
                  )}
                </>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
