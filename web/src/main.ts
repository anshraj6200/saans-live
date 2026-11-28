import './style.css'
import { Chart, registerables } from 'chart.js'

Chart.register(...registerables)
Chart.defaults.font.family = "'Inter', system-ui, sans-serif"
Chart.defaults.color = '#5b5f6b'
Chart.defaults.maintainAspectRatio = false

type Num = number | null
interface Day { date: string; horizon: number; aqi: number; lo: number; hi: number; category: string; cams: Num; persistence: Num }
interface CityRow { city: string; state: string; slug: string; bihar: boolean; latest: { date: string; aqi: number; category: string } | null; forecast: Day[] }
interface Forecast { issued: string | null; model_version: string | null; cities: CityRow[] }

const BASE = import.meta.env.BASE_URL + 'api/v1/'
const BANDS = [[50, 'Good', '#2e9d4f'], [100, 'Satisfactory', '#9bcb5a'], [200, 'Moderate', '#f2c94c'], [300, 'Poor', '#f2994a'], [400, 'Very Poor', '#e04f3f'], [500, 'Severe', '#8e1b2b']] as const
const color = (a: Num) => (a == null ? '#e6e1d6' : (BANDS.find(([m]) => a <= m) ?? BANDS[5])[2])
const $ = (id: string) => document.getElementById(id)!
const fmt = (n: Num, d = 0) => (n == null ? '—' : n.toLocaleString('en-IN', { maximumFractionDigits: d, minimumFractionDigits: d }))
const day = (s: string) => new Date(s + 'T00:00:00').toLocaleDateString('en-IN', { weekday: 'short', day: 'numeric', month: 'short' })
const charts = new Map<string, Chart>()
function draw(id: string, cfg: any) { charts.get(id)?.destroy(); charts.set(id, new Chart($(id) as HTMLCanvasElement, cfg)) }
const get = async <T>(p: string): Promise<T> => { const r = await fetch(BASE + p, { cache: 'no-cache' }); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json() }

let fc: Forecast
let biharOnly = false

function renderCards() {
  const q = ($('q') as HTMLInputElement).value.trim().toLowerCase()
  const sort = ($('sort') as HTMLSelectElement).value
  let rows = fc.cities.filter((c) => (!biharOnly || c.bihar) && (c.city.toLowerCase().includes(q) || c.state.toLowerCase().includes(q)))
  const tomorrow = (c: CityRow) => c.forecast.find((d) => d.horizon === 2)?.aqi ?? -1
  rows = rows.sort((a, b) => (sort === 'name' ? a.city.localeCompare(b.city) : tomorrow(b) - tomorrow(a)))
  $('cards').innerHTML = rows.map((c) => `
    <button class="card ${c.bihar ? 'bh' : ''}" data-slug="${c.slug}" aria-label="Details for ${c.city}">
      <div class="card-top"><b>${c.city}</b><span>${c.state}</span></div>
      <div class="days">${c.forecast.map((d) => `
        <div class="d"><small>${d.horizon === 1 ? 'Today' : 'Tomorrow'}</small>
          <span class="badge" style="--c:${color(d.aqi)}">${fmt(d.aqi)}</span>
          <em>${d.category}</em><i>${fmt(d.lo)}–${fmt(d.hi)}</i></div>`).join('') || '<p class="muted">No forecast</p>'}
      </div>
      <div class="card-foot">${c.latest ? `Yesterday ${fmt(c.latest.aqi)}` : ''}${c.forecast[1]?.cams != null ? ` · CAMS tmrw ${fmt(c.forecast[1].cams)}` : ''}</div>
    </button>`).join('') || '<p class="muted">No cities match.</p>'
}

async function openCity(slug: string) {
  const d = await get<any>(`cities/${slug}.json`)
  const sec = $('city'); sec.hidden = false
  $('city-name').textContent = `${d.city}, ${d.state}`
  const obs = d.observed.slice(-90)
  const labels: string[] = [...obs.map((o: any) => o.date), ...d.upcoming.map((u: any) => u.target).filter((t: string) => !obs.some((o: any) => o.date === t))]
  const byT = new Map<string, any>(d.forecasts.filter((f: any) => f.horizon === 1).map((f: any) => [f.target, f]))
  const up = new Map<string, any>(d.upcoming.map((u: any) => [u.target, u]))
  const at = (t: string, k: string) => (byT.get(t)?.[k] ?? up.get(t)?.[k === 'pred' ? 'aqi' : k] ?? null)
  draw('c-city', {
    type: 'line',
    data: { labels, datasets: [
      { label: '80% interval', data: labels.map((t) => at(t, 'hi')), borderColor: 'transparent', backgroundColor: 'rgba(224,89,42,.15)', fill: '+1', pointRadius: 0 },
      { label: '_lo', data: labels.map((t) => at(t, 'lo')), borderColor: 'transparent', pointRadius: 0 },
      { label: 'Observed', data: labels.map((t) => obs.find((o: any) => o.date === t)?.aqi ?? null), borderColor: '#1d2230', borderWidth: 1.6, pointRadius: 0 },
      { label: 'Saans Live forecast', data: labels.map((t) => at(t, 'pred')), borderColor: '#e0592a', borderWidth: 1.6, pointRadius: labels.map((t) => (up.has(t) ? 4 : 0)) },
      { label: 'CAMS forecast', data: labels.map((t) => at(t, 'cams')), borderColor: '#1d7874', borderDash: [4, 3], borderWidth: 1.2, pointRadius: 0 },
    ] },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom', labels: { filter: (i: any) => i.text !== '_lo' } }, tooltip: { filter: (i: any) => i.dataset.label !== '_lo' } },
      scales: { x: { ticks: { maxTicksLimit: 10, callback(this: any, v: number) { return day(this.getLabelForValue(v)) } }, grid: { display: false } }, y: { beginAtZero: true, grid: { color: '#eee' }, title: { display: true, text: 'AQI (CPCB)' } } } },
  })
  const rows = d.forecasts.filter((f: any) => f.actual != null && f.horizon === 1).slice(-10).reverse()
  $('city-table').innerHTML = rows.length ? `<table><thead><tr><th>Day</th><th>Forecast</th><th>Actual</th><th>Error</th><th>CAMS</th></tr></thead><tbody>${rows.map((r: any) =>
    `<tr><td>${day(r.target)}</td><td>${fmt(r.pred)} <span class="muted">(${fmt(r.lo)}–${fmt(r.hi)})</span></td><td><span class="pip" style="background:${color(r.actual)}"></span>${fmt(r.actual)}</td><td>${fmt(r.pred - r.actual)}</td><td>${fmt(r.cams)}</td></tr>`).join('')}</tbody></table>`
    : '<p class="muted">Forecasts are scored once the day is over. Check back tomorrow.</p>'
  $('city-weather').innerHTML = `<table><thead><tr><th>Day</th><th>Temp</th><th>Wind</th><th>Rain</th><th>Humidity</th></tr></thead><tbody>${d.weather.slice(-4).map((w: any) =>
    `<tr><td>${day(w.date)}</td><td>${fmt(w.temp_mean, 1)}°C</td><td>${fmt(w.wind_mean, 1)} km/h</td><td>${fmt(w.rain, 1)} mm</td><td>${fmt(w.rh_mean)}%</td></tr>`).join('')}</tbody></table>
    <p class="note">Calm wind, no rain and cool nights trap pollution near the ground.</p>`
  sec.scrollIntoView({ behavior: 'smooth' })
  history.replaceState(null, '', `#city=${slug}`)
}

function renderBoard(m: any, win: string) {
  const b = m.leaderboard?.[win]
  if (!b || !b.h1?.n) { $('board').innerHTML = '<p class="muted panel">Live scores appear after the first forecasts mature (one day after launch). Until then, see the holdout results in the model registry below.</p>'; return }
  const methods = ['Saans Live (LightGBM)', 'Persistence', 'CAMS forecast']
  const cell = (h: any, k: string) => {
    const vals = methods.map((x) => h[x]).filter((v) => v != null)
    return `<td class="${h[k] != null && h[k] === Math.min(...vals) ? 'best' : ''}">${fmt(h[k], 1)}</td>`
  }
  $('board').innerHTML = `<div class="panel"><table class="lb"><thead><tr><th>Mean absolute error (AQI points)</th><th>Today (h=1)</th><th>Tomorrow (h=2)</th></tr></thead><tbody>
    ${methods.map((k) => `<tr><td>${k}</td>${cell(b.h1, k)}${cell(b.h2, k)}</tr>`).join('')}
    <tr class="sub"><td>Forecasts scored</td><td>${fmt(b.h1.n)}</td><td>${fmt(b.h2.n)}</td></tr>
    <tr class="sub"><td>80% interval contained the truth</td><td>${fmt((b.h1.interval_coverage ?? 0) * 100)}%</td><td>${fmt((b.h2.interval_coverage ?? 0) * 100)}%</td></tr></tbody></table></div>`
}

async function main() {
  const [f, metrics, models, status] = await Promise.all([get<Forecast>('forecast.json'), get<any>('metrics.json'), get<any>('models.json'), get<any>('status.json')])
  fc = f
  const run = new Date(status.run_at)
  const nAlerts = status.alerts.length
  $('status').innerHTML = `<span class="dot ${nAlerts ? 'warn' : ''}"></span>Updated ${run.toLocaleString('en-IN', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'Asia/Kolkata' })} IST · model ${status.champion ?? '—'} · ${status.data.cities} cities · ${nAlerts ? `<a href="https://github.com/anshraj6200/saans-live/issues" target="_blank" rel="noopener">${nAlerts} alert${nAlerts > 1 ? 's' : ''}</a>` : 'all checks passed'}`
  $('issued').textContent = f.issued ? `Today and tomorrow · issued ${day(f.issued)}` : 'Forecasts are being prepared'
  $('legend').innerHTML = BANDS.map(([, n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join('') + '<span class="muted">Range = 80% prediction interval</span>'
  renderCards()
  $('q').addEventListener('input', renderCards); $('sort').addEventListener('change', renderCards)
  $('bihar').addEventListener('click', (e) => { biharOnly = !biharOnly; (e.currentTarget as HTMLElement).setAttribute('aria-pressed', String(biharOnly)); renderCards() })
  $('cards').addEventListener('click', (e) => { const c = (e.target as HTMLElement).closest('.card') as HTMLElement | null; if (c) openCity(c.dataset.slug!) })
  $('close-city').addEventListener('click', () => { $('city').hidden = true; history.replaceState(null, '', '#forecast') })

  const wins = [['7d', 'Last 7 days'], ['30d', 'Last 30 days'], ['all', 'Since launch']]
  $('win').innerHTML = wins.map(([k, l], i) => `<button role="tab" data-w="${k}" aria-selected="${i === 0}">${l}</button>`).join('')
  $('win').addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest('button'); if (!b) return; document.querySelectorAll('#win button').forEach((x) => x.setAttribute('aria-selected', String(x === b))); renderBoard(metrics, b.dataset.w!) })
  renderBoard(metrics, '7d')
  const dm = metrics.daily_mae ?? []
  draw('c-mae', {
    type: 'line',
    data: { labels: dm.map((r: any) => r.date), datasets: [
      { label: 'Saans Live', data: dm.map((r: any) => r.pred), borderColor: '#e0592a', backgroundColor: '#e0592a', tension: 0.25 },
      { label: 'Persistence', data: dm.map((r: any) => r.persistence), borderColor: '#8a8f9c', backgroundColor: '#8a8f9c', borderDash: [4, 3], tension: 0.25 },
      { label: 'CAMS', data: dm.map((r: any) => r.cams), borderColor: '#1d7874', backgroundColor: '#1d7874', tension: 0.25 },
    ] },
    options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { ticks: { callback(this: any, v: number) { return day(this.getLabelForValue(v)) } }, grid: { display: false } }, y: { beginAtZero: true, grid: { color: '#eee' }, title: { display: true, text: 'MAE' } } } },
  })

  $('registry').innerHTML = `<table><thead><tr><th>Model</th><th>Trained on data to</th><th>Holdout MAE</th><th>Persistence</th><th>Status</th></tr></thead><tbody>${models.models.map((m: any) =>
    `<tr title="${(m.gate.reasons ?? []).join('; ')}"><td><b>${m.version}</b><br><span class="muted">${(m.trigger ?? []).join(', ')}</span></td><td>${m.data_end}</td><td>${fmt(m.metrics.holdout_mae, 1)}</td><td>${fmt(m.metrics.persistence_mae, 1)}</td>
     <td><span class="st ${m.status}">${m.status}</span></td></tr>`).join('')}</tbody></table>
     <p class="note">A challenger is promoted only if it beats persistence on a 60-day holdout and is no more than 3% worse than the champion on the same live days. Hover a row for the gate’s reasons.</p>`
  $('checks').innerHTML = `<ul class="checks">${status.checks.map((c: any) => `<li class="${c.passed ? 'ok' : c.severity}"><span>${c.passed ? '✓' : '!'}</span><div><b>${c.name}</b><small>${c.detail}</small></div></li>`).join('')}</ul>
    <p class="note">Run ${status.mode} in ${fmt(status.seconds, 1)} s${status.trained ? ` · trained ${status.trained}` : ''} · ${fmt(status.data.observations)} city-days stored since ${status.data.first_date}</p>`
  $('drift').innerHTML = `<table><tbody>${(metrics.drift ?? []).map((d: any) => `<tr><td>${d.feature}</td><td>${fmt(d.psi, 3)}</td><td><span class="st ${d.status}">${d.status}</span></td></tr>`).join('')}</tbody></table>`
  const eps = [['forecast.json', 'Latest forecasts for all cities'], ['cities/patna.json', 'One city: history, scored forecasts, weather'], ['metrics.json', 'Leaderboard, daily error, drift'], ['models.json', 'Model registry'], ['status.json', 'Pipeline health and alerts']]
  $('endpoints').innerHTML = eps.map(([p, d]) => `<a href="api/v1/${p}" target="_blank" rel="noopener"><code>GET /api/v1/${p}</code><span>${d}</span></a>`).join('')

  const fromHash = () => { const s = location.hash.match(/city=([a-z-]+)/)?.[1]; if (s) openCity(s) }
  window.addEventListener('hashchange', fromHash)
  fromHash()
}

main().catch((e) => { $('status').textContent = `Could not load data: ${e.message}` })
