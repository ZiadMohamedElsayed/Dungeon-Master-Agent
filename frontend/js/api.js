const BASE = (() => {
  // Local dev: backend on :8000, frontend on :5000/file://
  if (typeof window !== 'undefined') {
    const h = window.location.hostname;
    if (h === 'localhost' || h === '127.0.0.1' || h === '') return 'http://localhost:8000';
    // codespaces / hosted: same host, backend port forwarded
    if (window.location.port === '5000') return `${window.location.protocol}//${h}:8000`;
  }
  return 'http://localhost:8000';
})();

async function jsonResponse(r, fallback) {
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || fallback);
  return data;
}

export async function checkHealth() {
  const r = await fetch(`${BASE}/health`);
  if (!r.ok) throw new Error('offline');
  return r.json();
}

export async function uploadLore(file) {
  const form = new FormData();
  form.append('file', file);
  const r = await fetch(`${BASE}/documents/lore/upload`, {
    method: 'POST',
    body: form,
  });
  return jsonResponse(r, 'Upload failed');
}

export async function deleteLore(filename) {
  const r = await fetch(`${BASE}/documents/lore/${encodeURIComponent(filename)}`, { method: 'DELETE' });
  return jsonResponse(r, 'Delete failed');
}

export async function getLoreList() {
  const r = await fetch(`${BASE}/documents/lore/list`);
  if (!r.ok) throw new Error('Failed to load lore list');
  return r.json();
}

export async function getConnections() {
  const r = await fetch(`${BASE}/connections/`);
  return jsonResponse(r, 'Failed to load connections');
}

export async function connectProvider(provider, apiKey, baseUrl) {
  const r = await fetch(`${BASE}/connections/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ provider, api_key: apiKey, base_url: baseUrl || null }),
  });
  return jsonResponse(r, 'Connection failed');
}

// ── Games ─────────────────────────────────────────────
export async function listGames() {
  const r = await fetch(`${BASE}/games/`);
  return jsonResponse(r, 'Failed to load games');
}

export async function createGame(title, model) {
  const r = await fetch(`${BASE}/games/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title: title || null, model: model || null }),
  });
  return jsonResponse(r, 'Failed to create game');
}

export async function getGame(gameId) {
  const r = await fetch(`${BASE}/games/${encodeURIComponent(gameId)}`);
  return jsonResponse(r, 'Failed to load game');
}

export async function getGameMessages(gameId, afterSeq = 0) {
  const r = await fetch(`${BASE}/games/${encodeURIComponent(gameId)}/messages?after_seq=${afterSeq}`);
  return jsonResponse(r, 'Failed to load messages');
}

export async function startGame(gameId, startedBy = null) {
  const r = await fetch(`${BASE}/games/${encodeURIComponent(gameId)}/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ started_by: startedBy }),
  });
  return jsonResponse(r, 'Failed to start game');
}

export async function startGameStream(gameId, startedBy = null, {
  onStatus = null,
  onToken = null,
} = {}) {
  const r = await fetch(`${BASE}/games/${encodeURIComponent(gameId)}/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ started_by: startedBy, stream: true }),
  });
  if (!r.ok) {
    let detail = 'Failed to start game';
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  let result = { answer: '', sources: {} };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const events = buf.split('\n\n');
    buf = events.pop();
    for (const ev of events) {
      const line = ev.trim();
      if (!line.startsWith('data:')) continue;
      const evt = JSON.parse(line.slice(5).trim());
      if (evt.type === 'status') {
        if (onStatus) onStatus(evt);
      } else if (evt.type === 'sources') {
        result.sources = evt.sources;
      } else if (evt.type === 'token') {
        result.answer += evt.token;
        if (onToken) onToken(evt.token, result.answer);
      } else if (evt.type === 'error') {
        throw new Error(evt.message || 'The Dungeon Master is silent...');
      } else if (evt.type === 'done') {
        result = { ...result, ...evt };
      }
    }
  }
  return result;
}

export async function joinGame(gameId, userId, displayName) {
  const r = await fetch(`${BASE}/games/${encodeURIComponent(gameId)}/join`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: userId, display_name: displayName || null }),
  });
  return jsonResponse(r, 'Failed to join game');
}

export async function playTurn(query, {
  gameId,
  evaluate = false,
  reference = null,
  stream = false,
  onToken = null,
  onStatus = null,
  onDice = null,
  onEnded = null,
  model = null,
  playerName = null,
  userId = null,
} = {}) {
  const body = {
    game_id: gameId,
    query,
    evaluate,
    reference,
    model: model || undefined,
    player_name: playerName || undefined,
    user_id: userId || undefined,
  };
  if (stream) {
    const r = await fetch(`${BASE}/chat/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...body, stream: true }),
    });
    if (!r.ok) {
      let detail = 'The DM is silent...';
      try { detail = (await r.json()).detail || detail; } catch {}
      throw new Error(detail);
    }
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let result = {
      answer: '',
      turn: 0,
      sources: { lore: [], summary: null, recent: [] },
      dice: [],
      ended: false,
      end_reason: null,
      game_status: 'active',
      player_seq: 0,
      dm_seq: 0,
    };
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const events = buf.split('\n\n');
      buf = events.pop();
      for (const ev of events) {
        const line = ev.trim();
        if (!line.startsWith('data:')) continue;
        const evt = JSON.parse(line.slice(5).trim());
        if (evt.type === 'token') {
          result.answer += evt.token;
          if (onToken) onToken(evt.token, result.answer);
        } else if (evt.type === 'dice') {
          result.dice.push(evt);
          if (onDice) onDice(evt);
        } else if (evt.type === 'sources') {
          result.sources = evt.sources;
        } else if (evt.type === 'status') {
          if (onStatus) onStatus(evt);
        } else if (evt.type === 'ended') {
          result.ended = true;
          result.end_reason = evt.reason;
          if (onEnded) onEnded(evt.reason);
        } else if (evt.type === 'error') {
          throw new Error(evt.message || 'The DM is silent...');
        } else if (evt.type === 'done') {
          result = { ...result, ...evt, answer: evt.answer, sources: evt.sources };
        }
      }
    }
    return result;
  }
  const r = await fetch(`${BASE}/chat/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return jsonResponse(r, 'The DM is silent...');
}
