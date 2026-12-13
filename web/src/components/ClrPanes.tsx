// Kraftwerk Studio for .NET: Types & Methods tree, Pseudo-C# (default),
// IL listing, CLR MLIR, User Strings, P/Invoke imports, Resources, and Xrefs.

import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { DockviewReact, type DockviewReadyEvent } from 'dockview';
import { CodeView } from './CodeView';
import { cLanguage, mlirLanguage } from '../lang/languages';

//===--- API ----------------------------------------------------------------===//

export interface ClrField {
  rid: number;
  token: number;
  name: string;
  type: string;
  flags: number;
}

export interface ClrMethod {
  rid: number;
  token: number;
  name: string;
  signature: string;
  flags: number;
  hasBody: boolean;
  isPInvoke: boolean;
}

export interface ClrType {
  rid: number;
  token: number;
  ns: string;
  name: string;
  fullName: string;
  baseType: string;
  flags: number;
  fields: ClrField[];
  methods: ClrMethod[];
}

export interface ClrView {
  ok: boolean;
  text: string;
  stats: string;
  error: string;
}

export interface ClrString { token: number; value: string }
export interface ClrResource { rid: number; name: string; size: number; embedded: boolean }
export interface ClrPInvoke {
  methodRid: number;
  methodToken: number;
  method: string;
  module: string;
  importName: string;
}
export interface ClrXref {
  methodRid: number;
  methodToken: number;
  method: string;
  ilOffset: number;
  kind: string;
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const clrApi = {
  types: () => call<ClrType[]>('/api/clr/types'),
  view: (methodRid: number, kind: 'csharp' | 'il' | 'clr', deobf: boolean) =>
    call<ClrView>(`/api/clr/view?method=${methodRid}&kind=${kind}&deobf=${deobf ? 1 : 0}`),
  strings: () => call<ClrString[]>('/api/clr/strings'),
  resources: () => call<ClrResource[]>('/api/clr/resources'),
  pinvokes: () => call<ClrPInvoke[]>('/api/clr/pinvokes'),
  xrefs: (token: number) => call<ClrXref[]>(`/api/clr/xrefs?token=${token}`),
};

//===--- Store --------------------------------------------------------------===//

type ClrTab = 'csharp' | 'il' | 'clr';

interface ClrState {
  types: ClrType[];
  selectedMethod: ClrMethod | null;
  selectedType: ClrType | null;
  tab: ClrTab;
  deobf: boolean;
  view: ClrView | null;
  strings: ClrString[];
  resources: ClrResource[];
  pinvokes: ClrPInvoke[];
  xrefs: ClrXref[];
  xrefLabel: string;
  busy: boolean;
  status: string;
}

let cs: ClrState = {
  types: [],
  selectedMethod: null,
  selectedType: null,
  tab: 'csharp',
  deobf: true,
  view: null,
  strings: [],
  resources: [],
  pinvokes: [],
  xrefs: [],
  xrefLabel: '',
  busy: false,
  status: '',
};

const listeners = new Set<() => void>();
function setCs(p: Partial<ClrState>) {
  cs = { ...cs, ...p };
  listeners.forEach((l) => l());
}
function useCs<T>(sel: (s: ClrState) => T): T {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => sel(cs),
  );
}

export function useClrStatus(): string {
  return useCs((s) => s.status);
}

async function loadMethodView(m: ClrMethod, tab = cs.tab, deobf = cs.deobf) {
  setCs({ selectedMethod: m, tab, deobf, busy: true, status: `Loading ${m.name}…` });
  try {
    const view = await clrApi.view(m.rid, tab, deobf);
    setCs({
      view,
      busy: false,
      status: view.ok ? (view.stats || `${m.name} (${tab})`) : view.error,
    });
  } catch (e: any) {
    setCs({ busy: false, status: String(e.message ?? e) });
  }
}

async function loadXrefs(token: number, label: string) {
  setCs({ xrefLabel: label, status: `Finding xrefs to ${label}…` });
  try {
    const xrefs = await clrApi.xrefs(token);
    setCs({ xrefs, status: `${xrefs.length} xref(s) to ${label}` });
  } catch (e: any) {
    setCs({ status: String(e.message ?? e) });
  }
}

async function initClrSession() {
  setCs({
    types: [], selectedMethod: null, selectedType: null, view: null,
    strings: [], resources: [], pinvokes: [], xrefs: [], xrefLabel: '',
    busy: true, status: 'Loading .NET assembly…',
  });
  try {
    const [types, strings, resources, pinvokes] = await Promise.all([
      clrApi.types(),
      clrApi.strings(),
      clrApi.resources(),
      clrApi.pinvokes(),
    ]);
    let firstMethod: ClrMethod | null = null;
    let firstType: ClrType | null = null;
    for (const t of types) {
      for (const m of t.methods) {
        if (m.hasBody) {
          firstMethod = m;
          firstType = t;
          break;
        }
      }
      if (firstMethod) break;
    }
    setCs({
      types, strings, resources, pinvokes,
      selectedType: firstType,
      busy: false,
      status: `${types.length} types · ${strings.length} strings · ${pinvokes.length} P/Invokes`,
    });
    if (firstMethod) await loadMethodView(firstMethod, 'csharp', cs.deobf);
  } catch (e: any) {
    setCs({ busy: false, status: String(e.message ?? e) });
  }
}

//===--- Panes --------------------------------------------------------------===//

function TypesPane() {
  const types = useCs((s) => s.types);
  const selected = useCs((s) => s.selectedMethod);
  const [filter, setFilter] = useState('');
  const [openTypes, setOpenTypes] = useState<Record<number, boolean>>({});

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return types;
    return types
      .map((t) => {
        if (t.fullName.toLowerCase().includes(q)) return t;
        const methods = t.methods.filter((m) => m.name.toLowerCase().includes(q));
        return methods.length ? { ...t, methods } : null;
      })
      .filter((t): t is ClrType => t !== null);
  }, [types, filter]);

  return (
    <div className="pane">
      <div className="pane-bar">
        <input className="filter" placeholder="Filter types / methods…"
               value={filter} onChange={(e) => setFilter(e.target.value)} />
      </div>
      <div className="scroll">
        {filtered.map((t) => {
          const isOpen = openTypes[t.rid] ?? (filtered.length <= 20 || !!filter);
          return (
            <div key={t.rid} style={{ marginBottom: 4 }}>
              <div className="row" style={{ fontWeight: 600, cursor: 'pointer' }}
                   onClick={() => setOpenTypes((o) => ({ ...o, [t.rid]: !isOpen }))}>
                <span style={{ marginRight: 4 }}>{isOpen ? '▾' : '▸'}</span>
                <span>{t.fullName}</span>
                <span className="muted" style={{ marginLeft: 'auto', fontSize: 11 }}>
                  {t.methods.length}
                </span>
              </div>
              {isOpen && t.methods.map((m) => (
                <div key={m.rid}
                     className={`row${selected?.rid === m.rid ? ' active' : ''}`}
                     style={{ paddingLeft: 20, cursor: 'pointer' }}
                     onClick={() => {
                       setCs({ selectedType: t });
                       loadMethodView(m);
                     }}
                     onContextMenu={(e) => {
                       e.preventDefault();
                       loadXrefs(m.token, `${t.name}.${m.name}`);
                     }}>
                  <span style={{ opacity: m.hasBody ? 1 : 0.55 }}>
                    {m.isPInvoke ? '[DllImport] ' : ''}{m.name}
                  </span>
                </div>
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function CodePane() {
  const m = useCs((s) => s.selectedMethod);
  const t = useCs((s) => s.selectedType);
  const tab = useCs((s) => s.tab);
  const deobf = useCs((s) => s.deobf);
  const view = useCs((s) => s.view);
  const busy = useCs((s) => s.busy);

  const lang = useMemo(() => (tab === 'clr' ? mlirLanguage : cLanguage), [tab]);
  const text = view ? (view.ok ? view.text : `// Error: ${view.error}`) : '// Select a method';

  return (
    <div className="pane">
      <div className="pane-bar" style={{ gap: 6 }}>
        <button className={tab === 'csharp' ? 'active' : ''}
                onClick={() => m && loadMethodView(m, 'csharp', deobf)}>C#</button>
        <button className={tab === 'il' ? 'active' : ''}
                onClick={() => m && loadMethodView(m, 'il', deobf)}>IL</button>
        <button className={tab === 'clr' ? 'active' : ''}
                onClick={() => m && loadMethodView(m, 'clr', deobf)}>CLR IR</button>
        <label style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 12, marginLeft: 8 }}>
          <input type="checkbox" checked={deobf}
                 onChange={(e) => m && loadMethodView(m, tab, e.target.checked)} />
          Deobfuscate
        </label>
        {m && (
          <button style={{ marginLeft: 'auto' }}
                  onClick={() => loadXrefs(m.token, `${t?.name ?? ''}.${m.name}`)}>
            Xrefs
          </button>
        )}
        {busy && <span className="muted">loading…</span>}
      </div>
      <div className="scroll" style={{ flex: 1 }}>
        <CodeView text={text} language={lang} />
      </div>
    </div>
  );
}

function DetailsPane() {
  const strings = useCs((s) => s.strings);
  const pinvokes = useCs((s) => s.pinvokes);
  const resources = useCs((s) => s.resources);
  const xrefs = useCs((s) => s.xrefs);
  const xrefLabel = useCs((s) => s.xrefLabel);
  const types = useCs((s) => s.types);
  const [subTab, setSubTab] = useState<'strings' | 'pinvokes' | 'resources' | 'xrefs'>('strings');
  const [filter, setFilter] = useState('');

  const jumpToMethod = (rid: number) => {
    for (const t of types) {
      const found = t.methods.find((m) => m.rid === rid);
      if (found) {
        setCs({ selectedType: t });
        loadMethodView(found);
        return;
      }
    }
  };

  useEffect(() => {
    if (xrefLabel) setSubTab('xrefs');
  }, [xrefLabel, xrefs]);

  const q = filter.trim().toLowerCase();

  return (
    <div className="pane">
      <div className="pane-bar" style={{ gap: 6 }}>
        <button className={subTab === 'strings' ? 'active' : ''}
                onClick={() => setSubTab('strings')}>Strings ({strings.length})</button>
        <button className={subTab === 'pinvokes' ? 'active' : ''}
                onClick={() => setSubTab('pinvokes')}>P/Invoke ({pinvokes.length})</button>
        <button className={subTab === 'resources' ? 'active' : ''}
                onClick={() => setSubTab('resources')}>Resources ({resources.length})</button>
        <button className={subTab === 'xrefs' ? 'active' : ''}
                onClick={() => setSubTab('xrefs')}>Xrefs ({xrefs.length})</button>
        <input className="filter" style={{ marginLeft: 'auto', maxWidth: 200 }}
               placeholder="Filter…" value={filter}
               onChange={(e) => setFilter(e.target.value)} />
      </div>
      <div className="scroll">
        {subTab === 'strings' && strings
          .filter((s) => !q || s.value.toLowerCase().includes(q))
          .slice(0, 500)
          .map((s) => (
            <div key={s.token} className="row" style={{ cursor: 'pointer' }}
                 onClick={() => loadXrefs(s.token, JSON.stringify(s.value))}>
              <span className="muted" style={{ marginRight: 8 }}>
                0x{s.token.toString(16)}
              </span>
              <span className="mono">{JSON.stringify(s.value)}</span>
            </div>
          ))}
        {subTab === 'pinvokes' && pinvokes
          .filter((p) => !q || p.method.toLowerCase().includes(q) || p.module.toLowerCase().includes(q))
          .map((p) => (
            <div key={p.methodToken} className="row" style={{ cursor: 'pointer' }}
                 onClick={() => jumpToMethod(p.methodRid)}>
              <span className="mono">{p.module}!{p.importName}</span>
              <span className="muted" style={{ marginLeft: 8 }}>{p.method}</span>
            </div>
          ))}
        {subTab === 'resources' && resources
          .filter((r) => !q || r.name.toLowerCase().includes(q))
          .map((r) => (
            <div key={r.rid} className="row">
              <span className="mono">{r.name}</span>
              <span className="muted" style={{ marginLeft: 'auto' }}>
                {r.embedded ? `${r.size} bytes` : 'external'}
              </span>
            </div>
          ))}
        {subTab === 'xrefs' && (
          <>
            {xrefLabel && (
              <div className="row muted" style={{ fontSize: 12 }}>
                References to {xrefLabel}:
              </div>
            )}
            {xrefs.map((x, idx) => (
              <div key={`${x.methodToken}-${x.ilOffset}-${idx}`} className="row"
                   style={{ cursor: 'pointer' }}
                   onClick={() => jumpToMethod(x.methodRid)}>
                <span className="muted" style={{ marginRight: 8 }}>
                  IL_{x.ilOffset.toString(16).padStart(4, '0')}
                </span>
                <span className="mono">{x.method}</span>
                <span className="muted" style={{ marginLeft: 'auto' }}>{x.kind}</span>
              </div>
            ))}
          </>
        )}
      </div>
    </div>
  );
}

const clrComponents = {
  types: TypesPane,
  code: CodePane,
  details: DetailsPane,
};

export function ClrDock() {
  useEffect(() => {
    initClrSession();
  }, []);

  const onReady = (e: DockviewReadyEvent) => {
    const left = e.api.addPanel({ id: 'clr-types', component: 'types', title: 'Types & Methods' });
    const center = e.api.addPanel({
      id: 'clr-code',
      component: 'code',
      title: 'Pseudo-C# / IL',
      position: { referencePanel: left, direction: 'right' },
    });
    e.api.addPanel({
      id: 'clr-details',
      component: 'details',
      title: 'Strings · P/Invoke · Resources · Xrefs',
      position: { referencePanel: center, direction: 'below' },
    });
    left.api.setSize({ width: 320 });
  };

  return (
    <DockviewReact
      components={clrComponents}
      onReady={onReady}
      theme={{ name: 'kw', className: 'dockview-theme-kw' }}
    />
  );
}
