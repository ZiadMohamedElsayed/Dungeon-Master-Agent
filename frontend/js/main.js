import {
  checkHealth, playTurn, getConnections, connectProvider,
  listGames, createGame, getGame, getGameMessages, startGameStream, joinGame,
} from './api.js';
import {
  hideEmptyState, appendPlayerMessage, appendDMMessage, appendSystemMessage,
  appendProgress, appendStreamingDM, renderTranscript, showEmptyState,
} from './chat.js';
import { setStatus, setTurnCount, refreshLoreList, initSidebar, showToast } from './sidebar.js';

const textarea = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');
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
const gameList = document.getElementById('gameList');
const gameBanner = document.getElementById('gameBanner');
const newGameBtn = document.getElementById('newGameBtn');
const joinGameBtn = document.getElementById('joinGameBtn');
const gameIdRow = document.getElementById('gameIdRow');
const gameIdValue = document.getElementById('gameIdValue');
const copyGameIdBtn = document.getElementById('copyGameIdBtn');
const joinModal = document.getElementById('joinModal');
const joinForm = document.getElementById('joinForm');
const joinNameInput = document.getElementById('joinNameInput');
const joinGameIdInput = document.getElementById('joinGameIdInput');
const joinGameList = document.getElementById('joinGameList');
const joinError = document.getElementById('joinError');
const cancelJoin = document.getElementById('cancelJoin');
const joinSubmit = document.getElementById('joinSubmit');

const MODEL_STORAGE_KEY = 'dm.model';
const GAME_STORAGE_KEY = 'dm.game';
const PLAYER_ID_KEY = 'dm.playerId';
const PLAYER_NAME_KEY = 'dm.playerName';

let providers = [];
let games = [];
let currentGame = null;
let lastSeq = 0;
let sending = false;

function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function playerIdentity() {
  let id = localStorage.getItem(PLAYER_ID_KEY);
  if (!id) {
    id = (crypto.randomUUID && crypto.randomUUID()) || `p-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    localStorage.setItem(PLAYER_ID_KEY, id);
  }
  const name = localStorage.getItem(PLAYER_NAME_KEY) || 'Adventurer';
  return { userId: id, playerName: name };
}

// ── Init ──────────────────────────────────────────────
async function init() {
  initSidebar();
  await Promise.all([
    ping(),
    refreshLoreList(),
    loadConnections(),
  ]);
  await loadGames();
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
    const chosen = [preferModel, currentGame?.model, saved, data.default, models[0]]
      .find(m => m && models.includes(m));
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

// ── Games ─────────────────────────────────────────────
const STATUS_LABELS = { lobby: 'Lobby', active: 'Active', ended: 'Ended' };

async function loadGames() {
  try {
    const data = await listGames();
    games = data.games || [];
  } catch {
    games = [];
  }
  renderGameList();
  if (!games.length) {
    currentGame = null;
    localStorage.removeItem(GAME_STORAGE_KEY);
    setTurnCount(0);
    renderGameChrome();
    renderTranscript([], 'Create a new game to begin the adventure...');
    return;
  }
  const saved = localStorage.getItem(GAME_STORAGE_KEY);
  const target = currentGame?.id || (games.some(g => g.id === saved) ? saved : games[0].id);
  await selectGame(target);
}

function renderGameList() {
  if (!games.length) {
    gameList.innerHTML = '<div class="game-empty">No games yet</div>';
    return;
  }
  gameList.innerHTML = games.map(g => `
    <button type="button" class="game-item ${currentGame?.id === g.id ? 'selected' : ''}" data-id="${esc(g.id)}">
      <span class="game-title">${esc(g.title)}</span>
      <span class="game-meta">
        <span class="status-badge ${esc(g.status)}">${STATUS_LABELS[g.status] || esc(g.status)}</span>
        <span>${g.turn_count ?? 0}t</span>
      </span>
    </button>
  `).join('');
  gameList.querySelectorAll('.game-item').forEach(btn => {
    btn.addEventListener('click', () => selectGame(btn.dataset.id));
  });
}

function renderGameChrome() {
  if (!currentGame) {
    gameBanner.hidden = true;
    gameBanner.innerHTML = '';
    gameIdRow.hidden = true;
    gameIdValue.textContent = '';
    textarea.disabled = true;
    sendBtn.disabled = true;
    textarea.placeholder = 'Create a new game to begin...';
    return;
  }
  gameIdRow.hidden = false;
  gameIdValue.textContent = currentGame.id;
  gameIdValue.title = currentGame.id;
  if (currentGame.status === 'lobby') {
    gameBanner.hidden = false;
    gameBanner.innerHTML = `
      <span class="banner-text">Lobby — ready when you are.</span>
      <button type="button" class="btn primary" id="startGameBtn">▶ Start Game</button>
    `;
    gameBanner.querySelector('#startGameBtn').addEventListener('click', onStartGame);
  } else if (currentGame.status === 'ended') {
    gameBanner.hidden = false;
    gameBanner.innerHTML = `
      <span class="banner-text">☠ Game Over${currentGame.end_reason ? ` — ${esc(currentGame.end_reason)}` : ''}</span>
      <button type="button" class="btn" id="newGameFromEnd">＋ New Game</button>
    `;
    gameBanner.querySelector('#newGameFromEnd').addEventListener('click', onCreateGame);
  } else {
    gameBanner.hidden = true;
    gameBanner.innerHTML = '';
  }
  const active = currentGame.status === 'active' && !sending;
  textarea.disabled = !active;
  sendBtn.disabled = !active;
  textarea.placeholder = currentGame.status === 'lobby'
    ? 'Press Start Game to begin...'
    : currentGame.status === 'ended'
      ? 'This game has ended.'
      : 'Describe your action or speak to the world...';
  if (currentGame.model && [...modelSelect.options].some(o => o.value === currentGame.model)) {
    modelSelect.value = currentGame.model;
  }
}

async function selectGame(gameId) {
  try {
    const game = await getGame(gameId);
    currentGame = game;
    localStorage.setItem(GAME_STORAGE_KEY, game.id);
    lastSeq = Math.max(0, ...(game.messages || []).map(m => m.seq || 0));
    renderTranscript(game.messages, 'The story awaits the first move...');
    setTurnCount(game.turn_count ?? 0);
    renderGameChrome();
    renderGameList();
  } catch (err) {
    showToast(`✗ ${err.message}`, 'error');
  }
}

async function refreshCurrentGame() {
  if (!currentGame) return;
  try {
    const game = await getGame(currentGame.id);
    currentGame = game;
    lastSeq = Math.max(0, ...(game.messages || []).map(m => m.seq || 0));
    renderTranscript(game.messages, 'The story awaits the first move...');
    setTurnCount(game.turn_count ?? 0);
  } catch {}
  renderGameChrome();
  renderGameList();
}

async function onCreateGame() {
  if (!modelSelect?.value) {
    openConnectModal();
    return;
  }
  const title = prompt('Name this adventure:', 'New Adventure');
  if (title === null) return;
  try {
    const game = await createGame(title.trim() || 'New Adventure', modelSelect.value);
    const { userId, playerName } = playerIdentity();
    try { await joinGame(game.id, userId, playerName); } catch {}
    currentGame = game;
    await loadGames();
    await selectGame(game.id);
    showToast('✦ Game created — press Start Game when ready', 'success');
  } catch (err) {
    showToast(`✗ ${err.message}`, 'error');
  }
}

async function onStartGame() {
  if (!currentGame) return;
  const { playerName } = playerIdentity();
  const button = document.getElementById('startGameBtn');
  if (button) {
    button.disabled = true;
    button.textContent = 'Starting...';
  }
  hideEmptyState();
  const progress = appendProgress('Preparing the adventure...');
  let streaming = null;
  try {
    await startGameStream(currentGame.id, playerName, {
      onStatus: evt => progress.setStatus(evt.stage, evt.label),
      onToken: (tok, full) => {
        if (!streaming) {
          progress.remove();
          streaming = appendStreamingDM();
        }
        streaming.update(full);
      },
    });
    progress.remove();
    await refreshCurrentGame();
    await loadGames();
    showToast('⚔ The adventure begins!', 'success');
    textarea.focus();
  } catch (err) {
    progress.remove();
    showToast(`✗ ${err.message}`, 'error');
    await refreshCurrentGame();
    await loadGames();
  }
}

async function onJoinGame() {
  joinError.textContent = '';
  joinNameInput.value = localStorage.getItem(PLAYER_NAME_KEY) || 'Adventurer';
  joinGameIdInput.value = '';
  joinModal.hidden = false;
  joinNameInput.focus();
  joinNameInput.select();
  renderJoinGameList([]);
  try {
    const data = await listGames();
    renderJoinGameList((data.games || []).filter(g => g.status !== 'ended'));
  } catch {}
}

function closeJoinModal() {
  joinModal.hidden = true;
}

function renderJoinGameList(items) {
  if (!items.length) {
    joinGameList.innerHTML = '<div class="join-game-empty">No open games — paste a game ID above.</div>';
    return;
  }
  joinGameList.innerHTML = items.map(g => `
    <button type="button" class="game-item join-game-item" data-id="${esc(g.id)}">
      <span class="game-title">${esc(g.title)}</span>
      <span class="game-meta">
        <span class="status-badge ${esc(g.status)}">${STATUS_LABELS[g.status] || esc(g.status)}</span>
        <span>${g.turn_count ?? 0}t</span>
      </span>
    </button>
  `).join('');
  joinGameList.querySelectorAll('.join-game-item').forEach(btn => {
    btn.addEventListener('click', () => {
      joinGameIdInput.value = btn.dataset.id;
      joinGameList.querySelectorAll('.join-game-item')
        .forEach(b => b.classList.toggle('selected', b === btn));
      joinError.textContent = '';
    });
  });
}

async function onJoinSubmit(e) {
  e.preventDefault();
  const gameId = joinGameIdInput.value.trim();
  if (!gameId) {
    joinError.textContent = 'Enter or pick a game ID first.';
    return;
  }
  const cleanName = joinNameInput.value.trim() || 'Adventurer';
  localStorage.setItem(PLAYER_NAME_KEY, cleanName);
  const { userId } = playerIdentity();
  joinSubmit.disabled = true;
  joinError.textContent = '';
  try {
    await joinGame(gameId, userId, cleanName);
    closeJoinModal();
    await loadGames();
    await selectGame(gameId);
    showToast('✦ Joined game', 'success');
  } catch (err) {
    joinError.textContent = err.message;
  } finally {
    joinSubmit.disabled = false;
  }
}

async function copyGameId() {
  if (!currentGame) return;
  try {
    await navigator.clipboard.writeText(currentGame.id);
    showToast('✦ Game ID copied', 'success');
  } catch {
    const ta = document.createElement('textarea');
    ta.value = currentGame.id;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
      showToast('✦ Game ID copied', 'success');
    } catch {
      showToast('✗ Could not copy — select the ID manually', 'error');
    }
    ta.remove();
  }
}

newGameBtn?.addEventListener('click', onCreateGame);
joinGameBtn?.addEventListener('click', onJoinGame);
copyGameIdBtn?.addEventListener('click', copyGameId);
joinForm?.addEventListener('submit', onJoinSubmit);
cancelJoin?.addEventListener('click', closeJoinModal);

// Poll for messages/status changes from other players.
setInterval(async () => {
  if (!currentGame || currentGame.status !== 'active' || sending) return;
  try {
    const { messages } = await getGameMessages(currentGame.id, lastSeq);
    if (messages && messages.length) {
      await refreshCurrentGame();
    }
  } catch {}
}, 3000);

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
  return {
    notation: `${n}d${sides}${m[3] || ''}`,
    result: `Rolled ${n}d${sides}${m[3] || ''}: [${rolls.join(', ')}]${m[3] || ''} = ${total} — describe how you use this result...`,
  };
}

// ── Send turn ─────────────────────────────────────────
async function sendTurn() {
  const query = textarea.value.trim();
  if (!query || sending) return;
  if (!currentGame) {
    showToast('Create a new game first', 'error');
    return;
  }
  if (currentGame.status !== 'active') {
    showToast(currentGame.status === 'lobby' ? 'Start the game first' : 'This game has ended', 'error');
    return;
  }

  textarea.value = '';
  textarea.style.height = 'auto';
  hideEmptyState();

  const dice = tryDice(query);
  if (dice) {
    appendPlayerMessage(query, playerIdentity().playerName);
    appendDMMessage('', '', null, [dice]);
    return;
  }

  const model = currentGame.model || modelSelect?.value || '';
  if (!model) {
    openConnectModal();
    return;
  }
  const { userId, playerName } = playerIdentity();
  appendPlayerMessage(query, playerName);

  const progress = appendProgress();
  sending = true;
  renderGameChrome();
  const useStream = streamToggle?.checked ?? false;
  const useEval = evalToggle?.checked ?? false;

  try {
    let data;
    if (useStream) {
      let streaming = null;
      data = await playTurn(query, {
        gameId: currentGame.id,
        stream: true,
        evaluate: useEval,
        model,
        playerName,
        userId,
        onStatus: evt => progress.setStatus(evt.stage, evt.label),
        onDice: evt => progress.finishStep(`🎲 ${evt.result}`),
        onToken: (tok, full) => {
          if (!streaming) {
            progress.remove();
            streaming = appendStreamingDM();
          }
          streaming.update(full);
        },
      });
      progress.remove();
      if (streaming) streaming.finish(data.answer, data.turn, data.sources, data.dice);
      else appendDMMessage(data.answer, data.turn, data.sources, data.dice);
    } else {
      data = await playTurn(query, {
        gameId: currentGame.id,
        evaluate: useEval,
        model,
        playerName,
        userId,
      });
      progress.remove();
      appendDMMessage(data.answer, data.turn, data.sources, data.dice);
    }
    setTurnCount(data.turn);
    await refreshCurrentGame();
    await loadGames();
    if (data.evaluation) appendSystemMessage(`✨ eval: ${JSON.stringify(data.evaluation)}`);
    if (currentGame?.status === 'ended') {
      showToast('☠ The game has ended', 'success');
    }
  } catch (err) {
    progress.remove();
    appendSystemMessage(`⚠ ${err.message}`, true);
    showToast(`✗ ${err.message}`, 'error');
    await refreshCurrentGame();
  } finally {
    sending = false;
    renderGameChrome();
    textarea.focus();
  }
}

init();
