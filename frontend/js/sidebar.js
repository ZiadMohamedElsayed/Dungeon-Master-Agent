import { uploadLore, deleteLore, getLoreList } from './api.js';

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
const escapeAttr = escapeHtml;

// ── Toast ─────────────────────────────────────────────
let toastTimer;
export function showToast(msg, type = '') {
  clearTimeout(toastTimer);
  document.querySelectorAll('.toast').forEach(t => t.remove());
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.body.appendChild(el);
  toastTimer = setTimeout(() => el.remove(), 3500);
}

// ── Server status ─────────────────────────────────────
export function setStatus(online) {
  document.getElementById('statusDot').className = 'status-dot' + (online ? '' : ' offline');
  document.getElementById('statusText').textContent = online ? 'The Tavern is Open' : 'Server Offline';
}

// ── Turn counter ──────────────────────────────────────
export function setTurnCount(n) {
  document.getElementById('turnNum').textContent = n;
}

// ── Lore list ─────────────────────────────────────────
export async function refreshLoreList() {
  try {
    const data = await getLoreList();
    const el = document.getElementById('loreList');
    const details = data.details || (data.documents || []).map(name => ({ name, chunks: '?' }));
    el.innerHTML = details.map(doc => `
      <div class="lore-item">
        <span title="${escapeAttr(doc.name)}">📄 ${escapeHtml(doc.name)}</span>
        <span class="chunks">${doc.chunks} chunks</span>
        <button type="button" class="del" data-file="${escapeAttr(doc.name)}"
                title="Remove ${escapeAttr(doc.name)}" aria-label="Remove lore">
          <svg viewBox="0 0 24 24" width="13" height="13" fill="none"
               stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 10v6M14 10v6"/>
          </svg>
        </button>
      </div>
    `).join('');
    el.querySelectorAll('.del').forEach(btn => {
      btn.addEventListener('click', async () => {
        const file = btn.dataset.file;
        btn.disabled = true;
        try {
          await deleteLore(file);
          showToast(`✦ ${file} removed`, 'success');
          await refreshLoreList();
        } catch (err) {
          btn.disabled = false;
          showToast(`✗ ${err.message}`, 'error');
        }
      });
    });
  } catch {}
}

// ── Upload ────────────────────────────────────────────
function setProgress(pct) {
  const prog = document.getElementById('uploadProgress');
  const bar = document.getElementById('uploadBar');
  if (pct === null) {
    setTimeout(() => { prog.classList.remove('active'); bar.style.width = '0%'; }, 600);
  } else {
    prog.classList.add('active');
    bar.style.width = pct + '%';
  }
}

async function handleUpload(file) {
  if (!file) return;
  setProgress(30);
  try {
    setProgress(70);
    const data = await uploadLore(file);
    setProgress(100);
    showToast(`✦ ${file.name} ingested — ${data.chunks_added} scrolls indexed`, 'success');
    await refreshLoreList();
  } catch (err) {
    showToast(`✗ ${err.message}`, 'error');
  } finally {
    setProgress(null);
  }
}

export function initSidebar() {
  // file input
  const fileInput = document.getElementById('loreFile');
  fileInput.addEventListener('change', e => {
    handleUpload(e.target.files[0]);
    e.target.value = '';
  });

  // drag & drop
  const zone = document.getElementById('uploadZone');
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    handleUpload(e.dataTransfer.files[0]);
  });
}
