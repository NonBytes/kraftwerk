import { useState } from 'react';
import { Modal } from './Dialogs';
import {
  DEFAULT_UI_SETTINGS, THEMES, type ThemeName,
  applyTheme, applyUiSettings, setState, useStore,
} from '../store';

const CODE_FONT_PRESETS: { label: string; value: string }[] = [
  { label: 'Theme default', value: '' },
  { label: 'JetBrains Mono', value: "'JetBrains Mono', monospace" },
  { label: 'Fira Code', value: "'Fira Code', monospace" },
  { label: 'Cascadia Code', value: "'Cascadia Code', monospace" },
  { label: 'Consolas', value: "Consolas, monospace" },
  { label: 'Source Code Pro', value: "'Source Code Pro', monospace" },
  { label: 'Menlo / Monaco', value: "Menlo, Monaco, monospace" },
  { label: 'Courier New', value: "'Courier New', monospace" },
];

const UI_FONT_PRESETS: { label: string; value: string }[] = [
  { label: 'Theme default', value: '' },
  { label: 'System UI', value: "system-ui, -apple-system, 'Segoe UI', sans-serif" },
  { label: 'Segoe UI', value: "'Segoe UI', sans-serif" },
  { label: 'Inter', value: "Inter, system-ui, sans-serif" },
  { label: 'Condensed (LCARS)', value: "'Antonio', 'DIN Condensed', 'Arial Narrow', sans-serif" },
  { label: 'Monospace', value: "var(--font-mono)" },
];

const CUSTOM_SENTINEL = '__custom__';

const close = () => setState({ dialog: null });

export function SettingsDialog() {
  const theme = useStore((s) => s.theme);
  const settings = useStore((s) => s.uiSettings);

  const codePresetMatch = CODE_FONT_PRESETS.some((p) => p.value === settings.codeFont);
  const uiPresetMatch = UI_FONT_PRESETS.some((p) => p.value === settings.uiFont);
  const [customCode, setCustomCode] = useState(!codePresetMatch && settings.codeFont !== '');
  const [customUi, setCustomUi] = useState(!uiPresetMatch && settings.uiFont !== '');

  return (
    <Modal title="Settings" onClose={close}>
      <div className="settings-section">
        <div className="settings-title">Appearance</div>
        <div className="settings-row">
          <label>Theme</label>
          <select value={theme} onChange={(e) => applyTheme(e.target.value as ThemeName)}>
            {THEMES.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
          </select>
        </div>
      </div>

      <div className="settings-section">
        <div className="settings-title">Fonts</div>
        <div className="settings-row">
          <label>Code font</label>
          <select
            value={customCode ? CUSTOM_SENTINEL : settings.codeFont}
            onChange={(e) => {
              if (e.target.value === CUSTOM_SENTINEL) {
                setCustomCode(true);
              } else {
                setCustomCode(false);
                applyUiSettings({ codeFont: e.target.value });
              }
            }}
          >
            {CODE_FONT_PRESETS.map((p) => <option key={p.label} value={p.value}>{p.label}</option>)}
            <option value={CUSTOM_SENTINEL}>Custom…</option>
          </select>
        </div>
        {customCode && (
          <div className="settings-row">
            <label>Custom code font</label>
            <input
              type="text"
              placeholder="e.g. 'Iosevka', monospace"
              value={settings.codeFont}
              onChange={(e) => applyUiSettings({ codeFont: e.target.value })}
            />
          </div>
        )}
        <div className="settings-row">
          <label>Code font size</label>
          <input
            type="range"
            min={10}
            max={24}
            step={0.5}
            value={settings.codeFontSize}
            onChange={(e) => applyUiSettings({ codeFontSize: Number(e.target.value) })}
          />
          <span className="settings-val">{settings.codeFontSize}px</span>
        </div>

        <div className="settings-row">
          <label>UI font</label>
          <select
            value={customUi ? CUSTOM_SENTINEL : settings.uiFont}
            onChange={(e) => {
              if (e.target.value === CUSTOM_SENTINEL) {
                setCustomUi(true);
              } else {
                setCustomUi(false);
                applyUiSettings({ uiFont: e.target.value });
              }
            }}
          >
            {UI_FONT_PRESETS.map((p) => <option key={p.label} value={p.value}>{p.label}</option>)}
            <option value={CUSTOM_SENTINEL}>Custom…</option>
          </select>
        </div>
        {customUi && (
          <div className="settings-row">
            <label>Custom UI font</label>
            <input
              type="text"
              placeholder="e.g. 'Roboto', sans-serif"
              value={settings.uiFont}
              onChange={(e) => applyUiSettings({ uiFont: e.target.value })}
            />
          </div>
        )}
        <div className="settings-row">
          <label>UI font size</label>
          <input
            type="range"
            min={11}
            max={18}
            step={0.5}
            value={settings.uiFontSize}
            onChange={(e) => applyUiSettings({ uiFontSize: Number(e.target.value) })}
          />
          <span className="settings-val">{settings.uiFontSize}px</span>
        </div>

        <div className="settings-preview">
          <span style={{ color: 'var(--addr)' }}>0x140001000</span>{'  '}
          <span style={{ color: 'var(--mnemonic)' }}>mov</span>{' '}
          <span style={{ color: 'var(--reg)' }}>rax</span>, [<span style={{ color: 'var(--reg)' }}>rcx</span>+<span style={{ color: 'var(--num)' }}>0x10</span>]{'\n'}
          <span style={{ color: 'var(--type)' }}>uint64_t</span> <span style={{ color: 'var(--func)' }}>check</span>(<span style={{ color: 'var(--type)' }}>uint8_t</span> *rcx) {'{'} <span style={{ color: 'var(--keyword)' }}>return</span> rcx[<span style={{ color: 'var(--num)' }}>0</span>]; {'}'}
        </div>
      </div>

      <div className="actions">
        <button
          className="btn"
          onClick={() => {
            setCustomCode(false);
            setCustomUi(false);
            applyUiSettings(DEFAULT_UI_SETTINGS);
          }}
        >
          Reset defaults
        </button>
        <button className="btn primary" onClick={close}>Close</button>
      </div>
    </Modal>
  );
}
