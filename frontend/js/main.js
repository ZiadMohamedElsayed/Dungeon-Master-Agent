import { checkHealth, playTurn, getTurnCount, getConnections, connectProvider } from './api.js';
import { hideEmptyState, appendPlayerMessage, appendDMMessage, appendSystemMessage, appendTyping } from './chat.js';
import { setStatus, setTurnCount, refreshLoreList, initSidebar, showToast } from './sidebar.js';

const textarea = document.getElementById('queryInput');
const sendBtn  = document.getElementById('sendBtn');
const streamToggle = document.getElementById('streamToggle');
const evalToggle = document.getElementById('evalToggle');
const modelSelect = document.getElementById('modelSelect');
const connectBtn = document.getElementById('connectBtn');
const connectModal = document.getElementById('connectModal');
const connectForm = document.getElementById('connectForm');
const providerSelect = document.getElementById('providerSelect');
const apiKeyInput = document.getElementById('apiKeyInput');
const apiKeyRow = document.getElementById('apiKeyRow');
const baseUrlInput = document.getElementById('baseUrlInput');
const baseUrlRow = document.getElementById('baseUrlRow');
const connectError = document.getElementById('connectError');
const connectSubmit = document.getElementById('connectSubmit');
const cancelConnect = document.getElementById('cancelConnect');
const MODEL_STORAGE_KEY = 'dm.model';
let providers = [];

// ── Init ──────────────────────────────────────────────
async function init() {
  initSidebar();
  await Promise.all([
    ping(),
    refreshLoreList(),
    loadTurnCount(),
    loadConnections(),
  ]);
  textarea.focus();
}

function openConnectModal() {
  connectError.textContent = '';
  connectModal.hidden = false;
  (providerSelect.value ? apiKeyInput : providerSelect).focus();
}

function closeConnectModal() {
  connectModal.hidden = true;
}

function updateProviderFields() {
  const provider = providers.find(p => p.id === providerSelect.value);
  if (!provider) return;
  baseUrlRow.hidden = !provider.needs_base_url;
  baseUrlInput.required = !!provider.needs_base_url;
  baseUrlInput.placeholder = provider.default_base_url || 'https://api.example.com/v1';
  if (provider.default_base_url) baseUrlInput.value = provider.default_base_url;
  else if (!provider.needs_base_url) baseUrlInput.value = '';
  apiKeyRow.hidden = provider.id === 'ollama';
  apiKeyInput.required = !!provider.needs_key;
  apiKeyInput.placeholder = provider.needs_key ? 'Paste your API key' : 'Optional API key';
}

async function loadConnections(preferModel = null) {
  try {
    const data = await getConnections();
    providers = data.providers || [];
    providerSelect.innerHTML = '';
    for (const provider of providers) {
      const opt = document.createElement('option');
      opt.value = provider.id;
      opt.textContent = provider.label;
      providerSelect.appendChild(opt);
    }
    updateProviderFields();

    const models = data.models || [];
    modelSelect.innerHTML = '';
    if (!models.length) {
      modelSelect.innerHTML = '<option value="">Connect an LLM to begin...</option>';
      modelSelect.disabled = true;
      openConnectModal();
      return;
    }
    for (const model of models) {
      const opt = document.createElement('option');
      opt.value = model;
      opt.textContent = model;
      modelSelect.appendChild(opt);
    }
    const saved = localStorage.getItem(MODEL_STORAGE_KEY);
    const chosen = [preferModel, saved, data.default, models[0]].find(m => m && models.includes(m));
    modelSelect.value = chosen;
    if (chosen) localStorage.setItem(MODEL_STORAGE_KEY, chosen);
    modelSelect.disabled = false;
  } catch (err) {
    console.warn('Could not load LLM connections:', err);
  }
}

connectBtn?.addEventListener('click', openConnectModal);
cancelConnect?.addEventListener('click', closeConnectModal);
providerSelect?.addEventListener('change', () => {
  apiKeyInput.value = '';
  baseUrlInput.value = '';
  updateProviderFields();
});
modelSelect?.addEventListener('change', () => {
  if (modelSelect.value) localStorage.setItem(MODEL_STORAGE_KEY, modelSelect.value);
});

connectForm?.addEventListener('submit', async e => {
  e.preventDefault();
  connectError.textContent = '';
  connectSubmit.disabled = true;
  try {
    const result = await connectProvider(providerSelect.value, apiKeyInput.value, baseUrlInput.value);
    apiKeyInput.value = '';
    await loadConnections(result.models?.[0] || null);
    closeConnectModal();
    showToast('LLM connected');
  } catch (err) {
    connectError.textContent = err.message;
  } finally {
    connectSubmit.disabled = false;
  }
});

async function ping() {
  try {
    await checkHealth();
    setStatus(true);
  } catch {
    setStatus(false);
  }
}

async function loadTurnCount() {
  try {
    const data = await getTurnCount();
    setTurnCount(data.turns ?? 0);
  } catch {
    setTurnCount(0);
  }
}

// ── Input handling ────────────────────────────────────
textarea.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendTurn();
  }
});

textarea.addEventListener('input', () => {
  textarea.style.height = 'auto';
  textarea.style.height = Math.min(textarea.scrollHeight, 140) + 'px';
});

sendBtn.addEventListener('click', sendTurn);

// /roll dice command (local, no backend needed)
function tryDice(query) {
  const m = query.trim().match(/^\/roll\s+(\d*)d(\d+)([+-]\d+)?$/i);
  if (!m) return null;
  const n = Math.min(parseInt(m[1] || '1', 10), 100);
  const sides = parseInt(m[2], 10);
  const mod = parseInt(m[3] || '0', 10);
  if (sides < 2 || sides > 1000) return null;
  const rolls = Array.from({ length: n }, () => 1 + Math.floor(Math.random() * sides));
  const total = rolls.reduce((a, b) => a + b, 0) + mod;
  return `🎲 Rolled ${n}d${sides}${m[3] || ''}: [${rolls.join(', ')}]${m[3] || ''} = **${total}** — describe how you use this result...`;
}

// ── Send turn ─────────────────────────────────────────
async function sendTurn() {
  const query = textarea.value.trim();
  if (!query) return;

  textarea.value = '';
  textarea.style.height = 'auto';
  hideEmptyState();

  const dice = tryDice(query);
  if (dice) {
    appendPlayerMessage(query);
    appendDMMessage(dice, '', null);
    return;
  }
  const model = modelSelect?.value || '';
  if (!model) {
    openConnectModal();
    return;
  }
  appendPlayerMessage(query);

  const typingEl = appendTyping();
  sendBtn.disabled = true;
  const useStream = streamToggle?.checked ?? false;
  const useEval = evalToggle?.checked ?? false;

  try {
    if (useStream) {
      // live-update a placeholder DM bubble
      typingEl.remove();
      const { appendStreamingDM } = await import('./chat.js');
      const { update, finish } = appendStreamingDM();
      const data = await playTurn(query, {
        stream: true,
        evaluate: useEval,
        model,
        onToken: (tok, full) => update(full),
      });
      finish(data.answer, data.turn, data.sources);
      setTurnCount(data.turn);
      if (data.evaluation) appendSystemMessage(`✨ eval: ${JSON.stringify(data.evaluation)}`);
    } else {
      const data = await playTurn(query, { evaluate: useEval, model });
      typingEl.remove();
      appendDMMessage(data.answer, data.turn, data.sources);
      setTurnCount(data.turn);
      if (data.evaluation) appendSystemMessage(`✨ eval: ${JSON.stringify(data.evaluation)}`);
    }
  } catch (err) {
    typingEl.remove();
    appendSystemMessage(`⚠ ${err.message}`, true);
    showToast(`✗ ${err.message}`, 'error');
  } finally {
    sendBtn.disabled = false;
    textarea.focus();
  }
}

init();
