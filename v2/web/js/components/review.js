/* The LLM review panel: which resume line supports each requirement.
 *
 * Shown only when the server has it on (RBA_REVIEW=on). It never changes the
 * score above it. Every "strong"/"weak" claim carries a quote the server has
 * checked against the resume; claims whose quote was not found arrive already
 * downgraded and are listed as such. The resume goes to local models only. */
import { html, raw } from '../dom.js';
import { state } from '../store.js';

const LABEL = { strong: 'supported', weak: 'partly', none: 'missing' };
const CHIP = { strong: 'chip-verified', weak: 'chip-needs_measure', none: 'chip-rejected' };

export function reviewBox() {
  const r = state.review;
  if (!r.enabled) return '';
  const hasTarget = !!(state.target.jd_text || state.target.role_key);
  const button = html`<button class="btn" id="reviewGo" type="button"
      ${r.loading || !hasTarget ? 'disabled' : ''}>${r.loading ? 'Reading…' : 'Review with a local model'}</button>`;
  let body = '';
  if (r.error) {
    body = html`<p class="note">${r.error}</p>`;
  } else if (r.result) {
    const rows = r.result.requirements.map((q) => html`<li>
      <span class="chip ${CHIP[q.support]}">${LABEL[q.support]}</span> <strong>${q.requirement}</strong>
      ${q.quote ? raw(html`<div class="note mono" style="font-size:11.5px">“${q.quote}”</div>`) : ''}
      <div class="note" style="font-size:11px">${q.reason}</div>
    </li>`);
    const dropped = r.result.dropped_unverified.length
      ? html`<p class="note">Downgraded because the quoted line was not in your resume: ${r.result.dropped_unverified.join(', ')}.</p>`
      : '';
    body = html`<ul class="evidence-chain" style="list-style:none;padding:0">${raw(rows.join(''))}</ul>
      ${raw(dropped)}
      <p class="note">Model: ${r.result.model}${r.result.cached ? ' (cached)' : ''}. This is a reading to
      argue with, not part of the score.</p>`;
  }
  return html`<div class="box review">
    <h2>Requirement-by-requirement review</h2>
    <p class="note">A local model lists the posting's main requirements and quotes the line that supports each.
    Your resume never leaves this machine.</p>
    <div class="row">${raw(button)}</div>
    ${raw(body)}
  </div>`;
}
