import { useEffect, useState } from 'react';
import { api, big, hex, type Xref } from '../api';
import { goTo, navigate, setState, useStore, displayName, shownName } from '../store';
import { showPane } from '../App';
import { VirtualList } from './VirtualList';

export function StringsPane() {
  const session = useStore((s) => s.session);
  const [filter, setFilter] = useState('');
  const [rows, setRows] = useState<[string, string, boolean][]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!session) { setRows([]); return; }
    setLoading(true);
    const t = setTimeout(() => {
      api.strings(filter).then(setRows).catch(() => setRows([])).finally(() => setLoading(false));
    }, 250);
    return () => clearTimeout(t);
  }, [filter, session]);

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter strings…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        {loading && <div className="spinner" />}
      </div>
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const [a, s, w] = rows[i];
          return (
            <div key={a} style={style} className="vrow frow" onClick={() => { const addr = big(a); navigate(addr); setState({ xrefsFor: addr }); showPane('xrefs'); }} title={s}>
              <span className="faddr">{a.replace(/^0x/, '')}</span>
              <span style={{ color: 'var(--fg-dim)', width: '2ch' }}>{w ? 'W' : ''}</span>
              <span style={{ color: 'var(--str)', overflow: 'hidden', textOverflow: 'ellipsis' }}>{JSON.stringify(s)}</span>
            </div>
          );
        }} />
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length}{rows.length >= 200000 ? '+' : ''} strings
      </div>
    </div>
  );
}

export function GuidsPane() {
  const session = useStore((s) => s.session);
  const [filter, setFilter] = useState('');
  const [rows, setRows] = useState<{
    addr: string;
    guid: string;
    label: string;
    knownName: string;
    kind: 'binary' | 'string';
    xrefs: { from: string; funcAddr: string | null; funcName: string; kind: string }[];
  }[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!session) { setRows([]); setSelected(null); return; }
    setLoading(true);
    const t = setTimeout(() => {
      api.guids(filter).then(setRows).catch(() => setRows([])).finally(() => setLoading(false));
    }, 150);
    return () => clearTimeout(t);
  }, [filter, session]);

  const activeGuid = rows.find((r) => r.addr === selected) ?? null;

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter GUIDs (value, label, address)…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        {loading && <div className="spinner" />}
      </div>
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const g = rows[i];
          const isSel = g.addr === selected;
          return (
            <div key={g.addr} style={style}
                 className={'vrow frow link' + (isSel ? ' cursor' : '')}
                 onClick={() => {
                   setSelected(g.addr);
                   const addr = big(g.addr);
                   navigate(addr);
                   setState({ xrefsFor: addr });
                   showPane('xrefs');
                 }}
                 title={`${g.label}: ${g.guid} @ ${g.addr} (${g.kind}, ${g.xrefs.length} xrefs)`}>
              <span className="faddr" style={{ width: 68 }}>{g.label}</span>
              <span className="fname" style={{ color: 'var(--str)' }}>{g.guid}</span>
              <span style={{ color: 'var(--fg-dim)', fontSize: 11, marginLeft: 'auto', paddingRight: 6 }}>
                {g.xrefs.length}x
              </span>
            </div>
          );
        }} />
      </div>
      {activeGuid && activeGuid.xrefs.length > 0 && (
        <div style={{ borderTop: '1px solid var(--border)', maxHeight: 150, overflowY: 'auto' }} className="mono">
          <div style={{ padding: '3px 8px', fontSize: 11, color: 'var(--fg-dim)' }}>
            {activeGuid.label} xrefs ({activeGuid.xrefs.length})
          </div>
          {activeGuid.xrefs.map((x, idx) => (
            <div key={`${x.from}-${idx}`} className="vrow frow link" style={{ position: 'static' }}
                 onClick={() => goTo(big(x.from))}
                 title={`${x.from} in ${x.funcName || x.funcAddr || 'data'}`}>
              <span className="faddr">{x.from.replace(/^0x/, '')}</span>
              <span className="fname">{x.funcName ? shownName(x.funcName) : (x.funcAddr ?? 'data')}</span>
              <span style={{ color: 'var(--fg-dim)', fontSize: 11, marginLeft: 'auto', paddingRight: 6 }}>
                {x.kind}
              </span>
            </div>
          ))}
        </div>
      )}
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length} GUIDs
      </div>
    </div>
  );
}

export function CryptoPane() {
  const session = useStore((s) => s.session);
  const [filter, setFilter] = useState('');
  const [rows, setRows] = useState<[string, string][]>([]);
  const [libs, setLibs] = useState<{ library: string; evidence: string[]; structs: string[] }[]>([]);
  const [fns, setFns] = useState<{ addr: string; name: string; tables: string[] }[]>([]);
  const [loadedMsg, setLoadedMsg] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!session) { setLibs([]); setFns([]); setLoadedMsg(''); return; }
    api.cryptoLibraries().then(setLibs).catch(() => setLibs([]));
    api.cryptoFunctions().then(setFns).catch(() => setFns([]));
  }, [session]);

  useEffect(() => {
    if (!session) { setRows([]); return; }
    setLoading(true);
    const t = setTimeout(() => {
      api.crypto(filter).then(setRows).catch(() => setRows([])).finally(() => setLoading(false));
    }, 150);
    return () => clearTimeout(t);
  }, [filter, session]);

  const loadStructs = () => {
    api.applyCryptoTypes()
      .then((r) => setLoadedMsg(r.added > 0 ? `Loaded ${r.added} structs` : 'Already loaded'))
      .catch(() => setLoadedMsg('Failed'));
  };

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter crypto tables…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        {loading && <div className="spinner" />}
      </div>
      {libs.length > 0 && (
        <div className="pane-header" style={{ flexWrap: 'wrap', gap: 6, fontSize: 12, color: 'var(--fg-dim)' }}>
          <span>
            Libraries: {libs.map((l) => `${l.library} (${l.structs.join(', ')})`).join(' · ')}
          </span>
          <button onClick={loadStructs} style={{ marginLeft: 'auto', fontSize: 11 }}>Load structs</button>
          {loadedMsg && <span style={{ color: 'var(--str)' }}>{loadedMsg}</span>}
        </div>
      )}
      {fns.length > 0 && (
        <div style={{ borderBottom: '1px solid var(--border)', maxHeight: 160, overflowY: 'auto' }} className="mono">
          <div style={{ padding: '3px 8px', fontSize: 11, color: 'var(--fg-dim)' }}>
            Crypto functions ({fns.length})
          </div>
          {fns.map((f) => (
            <div key={f.addr} className="vrow frow" style={{ position: 'static' }}
                 onClick={() => goTo(big(f.addr))} title={`${f.name} (${f.addr}) — ${f.tables.join(', ')}`}>
              <span className="faddr">{f.addr.replace(/^0x/, '')}</span>
              <span className="fname">{shownName(f.name)}</span>
              <span style={{ color: 'var(--fg-dim)', fontSize: 11, marginLeft: 'auto', paddingRight: 6 }}>
                {f.tables.join(', ')}
              </span>
            </div>
          ))}
        </div>
      )}
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const [a, name] = rows[i];
          return (
            <div key={a} style={style} className="vrow frow" onClick={() => { const addr = big(a); navigate(addr); setState({ xrefsFor: addr }); showPane('xrefs'); }} title={`${name} (${a})`}>
              <span className="faddr">{a.replace(/^0x/, '')}</span>
              <span className="fname" style={{ color: 'var(--func)' }}>{name}</span>
            </div>
          );
        }} />
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length} crypto tables
      </div>
    </div>
  );
}

export function XrefsPane() {
  const target = useStore((s) => s.xrefsFor);
  const func = useStore((s) => s.func);
  useStore((s) => s.demangle); // names shown demangled
  const [rows, setRows] = useState<Xref[]>([]);
  // the first request after opening waits for the cross-reference index
  const [state, setLoad] = useState<'idle' | 'loading' | 'error'>('idle');
  const [err, setErr] = useState('');
  const addr = target ?? (func ? big(func.addr) : null);

  useEffect(() => {
    if (addr === null) { setRows([]); setLoad('idle'); return; }
    let live = true;
    setRows([]);
    setLoad('loading');
    api.xrefs(addr)
      .then((r) => { if (live) { setRows(r); setLoad('idle'); } })
      .catch((e: any) => { if (live) { setRows([]); setErr(String(e.message ?? e)); setLoad('error'); } });
    return () => { live = false; };
  }, [addr]);

  return (
    <div className="pane">
      <div className="pane-header" style={{ color: 'var(--fg-dim)' }}>
        {addr !== null ? <>References to <b style={{ color: 'var(--func)' }}>{shownName(displayName(addr))}</b> ({hex(addr)}) · {state === 'loading' ? 'looking… (the first time indexes the binary)' : state === 'error' ? err : rows.length}</> : 'Press x in the disassembly'}
      </div>
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const x = rows[i];
          return (
            <div key={x.from} style={style} className="vrow frow" onClick={() => navigate(big(x.from))}>
              <span className="faddr">{x.from.replace(/^0x/, '')}</span>
              <span style={{ color: x.kind === 'call' ? 'var(--call)' : x.kind === 'jump' ? 'var(--jump)' : 'var(--str)', width: '5ch' }}>{x.kind}</span>
              <span className="fname">{x.functionName}</span>
            </div>
          );
        }} />
      </div>
    </div>
  );
}
