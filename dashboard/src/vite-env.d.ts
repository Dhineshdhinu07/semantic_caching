/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "1" forces the mock dataset even when the gateway is reachable. */
  readonly VITE_DEMO?: string;
  /** Overrides the API prefix. Defaults to /api/v1. */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
