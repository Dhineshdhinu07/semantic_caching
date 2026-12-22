import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
// app.css imports tokens.css and base.css ahead of its own rules.
import './styles/app.css';

const container = document.getElementById('root');
if (!container) {
  throw new Error('index.html is missing the #root element');
}

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
