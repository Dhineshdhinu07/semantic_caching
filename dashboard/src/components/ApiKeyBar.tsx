import { useId, useState } from 'react';

import { clearApiKey, hasApiKey, setApiKey } from '../lib/apiKey';

interface ApiKeyBarProps {
  /** True when the gateway refused the current key, or none has been supplied. */
  unauthorised: boolean;
  onSaved: () => void;
}

/**
 * Lets an operator supply the gateway API key.
 *
 * Shown only when it is needed, because a credential field permanently occupying the
 * top of a dashboard trains people to type secrets into whatever asks. The key is held
 * in sessionStorage and never leaves the browser except as the X-API-Key header.
 */
export function ApiKeyBar({ unauthorised, onSaved }: ApiKeyBarProps) {
  const fieldId = useId();
  const [value, setValue] = useState('');
  const [saved, setSaved] = useState(false);

  if (!unauthorised && hasApiKey()) return null;

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!value.trim()) return;
    setApiKey(value);
    setValue('');
    setSaved(true);
    onSaved();
  }

  function forget() {
    clearApiKey();
    setSaved(false);
    onSaved();
  }

  return (
    <section className="keybar" aria-labelledby={`${fieldId}-heading`}>
      <div className="keybar__text">
        <h2 className="keybar__heading" id={`${fieldId}-heading`}>
          API key required
        </h2>
        <p className="keybar__hint">
          The gateway refused this request. Supply a tenant key to load live figures. It
          is kept for this browser tab only and sent as the X-API-Key header.
        </p>
      </div>

      <form className="keybar__form" onSubmit={submit}>
        <label className="keybar__label" htmlFor={fieldId}>
          API key
        </label>
        <input
          id={fieldId}
          className="keybar__input"
          type="password"
          value={value}
          autoComplete="off"
          spellCheck={false}
          placeholder="paste your key"
          onChange={(event) => setValue(event.target.value)}
        />
        <button className="button button--primary" type="submit" disabled={!value.trim()}>
          Save
        </button>
        {(saved || hasApiKey()) && (
          <button className="button" type="button" onClick={forget}>
            Forget
          </button>
        )}
      </form>
    </section>
  );
}
