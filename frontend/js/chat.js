const messagesEl = document.getElementById('messages');

function escHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function formatDMText(text) {
  return escHtml(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/\n/g, '<br>');
}

function scrollBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

export function hideEmptyState() {
  const el = document.getElementById('emptyState');
  if (el) el.remove();
}

export function showEmptyState(text = 'Upload your world lore, then create a new game to begin the adventure...') {
  messagesEl.innerHTML = `
    <div class="empty-state" id="emptyState">
      <div class="big-icon">🎲</div>
      <p>${text}</p>
    </div>`;
}

export function appendPlayerMessage(text, playerName = null) {
  const el = document.createElement('div');
  el.className = 'message player';
  el.innerHTML = `
    <div class="msg-header">
      <span class="role">⚔ ${escHtml(playerName || 'Adventurer')}</span>
    </div>
    <div class="msg-body">${escHtml(text)}</div>
  `;
  messagesEl.appendChild(el);
  scrollBottom();
}

export function appendDMMessage(text, turn, sources, dice = null) {
  const id = 'src-' + Date.now() + '-' + Math.random().toString(36).slice(2, 7);
  const hasLore = sources?.lore?.length > 0;
  const summary = sources?.summary;
  const hasSummary = !!(summary && summary.snippet);
  const hasRecent = sources?.recent?.length > 0;
  const hasSources = hasLore || hasSummary || hasRecent;

  const loreSrcs = [...new Map((sources?.lore || []).map(s => [s.source, s])).values()]
    .map(s => `
      <div class="source-chip">
        <span class="chip-file">📜 ${escHtml(s.source)}</span>
        <span class="chip-snippet">${escHtml(s.snippet)}</span>
      </div>`).join('');

  const recentSrcs = (sources?.recent || []).map(r => `
    <div class="source-chip">
      <span class="chip-file">↩ Turn ${escHtml(r.turn)}</span>
      <span class="chip-snippet">${escHtml(r.snippet)}</span>
    </div>`).join('');

  const diceHtml = (dice || []).length
    ? `<div class="dice-log">${dice.map(d => `<div class="dice-note">🎲 ${escHtml(d.result)}</div>`).join('')}</div>`
    : '';

  const el = document.createElement('div');
  el.className = 'message dm';
  el.innerHTML = `
    <div class="msg-header">
      <span class="role">☠ Dungeon Master</span>
      ${turn > 0 ? `<span class="turn-badge">Turn ${escHtml(turn)}</span>` : ''}
    </div>
    <div class="msg-body">${formatDMText(text)}</div>
    ${diceHtml}
    ${hasSources ? `
      <div class="sources-toggle" data-target="${id}">
        <span class="arrow">▶</span> Sources consulted
      </div>
      <div class="sources-panel" id="${id}">
        ${hasLore ? `<div class="source-group"><div class="source-group-label">World Lore</div>${loreSrcs}</div>` : ''}
        ${hasSummary ? `<div class="source-group"><div class="source-group-label">Campaign Summary</div><div class="source-chip"><span class="chip-snippet">${escHtml(summary.snippet)}</span></div></div>` : ''}
        ${hasRecent ? `<div class="source-group"><div class="source-group-label">Recent Turns</div>${recentSrcs}</div>` : ''}
      </div>
    ` : ''}
  `;

  // wire sources toggle
  const toggle = el.querySelector('.sources-toggle');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const panel = document.getElementById(toggle.dataset.target);
      const open = panel.classList.toggle('open');
      toggle.classList.toggle('open', open);
    });
  }

  messagesEl.appendChild(el);
  scrollBottom();
}

export function renderTranscript(messages, emptyText) {
  messagesEl.innerHTML = '';
  if (!messages || !messages.length) {
    showEmptyState(emptyText);
    return;
  }
  for (const msg of messages) {
    if (msg.role === 'player') {
      appendPlayerMessage(msg.content, msg.player_name);
    } else if (msg.role === 'dm') {
      appendDMMessage(msg.content, msg.turn, msg.sources, msg.dice);
    } else {
      appendSystemMessage(msg.content);
    }
  }
}

export function appendSystemMessage(text, isError = false) {
  const el = document.createElement('div');
  el.className = 'system-msg' + (isError ? ' error' : '');
  el.textContent = text;
  messagesEl.appendChild(el);
  scrollBottom();
}

export function appendStreamingDM() {
  const el = document.createElement('div');
  el.className = 'message dm';
  el.innerHTML = `
    <div class="msg-header"><span class="role">☠ Dungeon Master</span></div>
    <div class="msg-body"></div>
  `;
  messagesEl.appendChild(el);
  const body = el.querySelector('.msg-body');
  return {
    update: (fullText) => { body.innerHTML = formatDMText(fullText); scrollBottom(); },
    finish: (fullText, turn, sources, dice) => { el.remove(); appendDMMessage(fullText, turn, sources, dice); },
  };
}

export function appendTyping() {
  const el = document.createElement('div');
  el.className = 'typing';
  el.innerHTML = `
    <div class="typing-dots"><span></span><span></span><span></span></div>
    <span class="typing-text">The Dungeon Master weaves the tale...</span>
  `;
  messagesEl.appendChild(el);
  scrollBottom();
  return el;
}
