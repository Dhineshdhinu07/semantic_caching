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
  const [error, setError] = useState<string | null>(null);

  if (!unauthorised && hasApiKey()) return null;

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!value.trim()) {
      // Validate on submit rather than disabling the button: a dimmed control
      // that never says what it wants leaves the keyboard with nothing to read.
      setError('Enter the key before saving.');
      return;
    }
    setApiKey(value);
    setValue('');
    setError(null);
    setSaved(true);
    onSaved();
  }

  function forget() {
    clearApiKey();
    setSaved(false);
    setError(null);
    onSaved();
  }

  return (
    <section className="keybar" aria-labelledby={`${fieldId}-heading`}>
      <div className="keybar__text">
        <h2 className="keybar__heading" id={`${fieldId}-heading`}>
          {unauthorised ? 'API key required' : 'No API key set'}
        </h2>
        {/* Two states, because this bar also shows before anything has been
            asked of the gateway, and saying it refused a request it never saw
            is a lie the operator will act on. */}
        <p className="keybar__hint">
          {unauthorised
            ? 'The gateway refused this request. Supply a tenant key to load live figures.'
            : 'The gateway may ask for a tenant key before it returns figures.'}{' '}
          A key is kept for this browser tab only and sent as the X-API-Key header.
        </p>
      </div>

      <form className="keybar__form" onSubmit={submit} noValidate>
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
          aria-invalid={error !== null}
          aria-describedby={error ? `${fieldId}-error` : undefined}
          onChange={(event) => {
            setValue(event.target.value);
            if (error) setError(null);
          }}
        />
        {/* No button--primary: this screen spends its one brass fill on the
            selected window, so the submit leads by position and by being the
            form's default action. */}
        <button className="button" type="submit">
          Save
        </button>
        {(saved || hasApiKey()) && (
          <button className="button" type="button" onClick={forget}>
            Forget
          </button>
        )}
        {error ? (
          <p className="keybar__error" id={`${fieldId}-error`} role="alert">
            {error}
          </p>
        ) : null}
      </form>
    </section>
  );
}
