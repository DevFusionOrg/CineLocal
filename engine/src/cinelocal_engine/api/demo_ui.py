"""Self-contained local HTML demo UI served at GET / for interactive testing."""

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CineLocal — Offline Engine Demo</title>
  <style>
    :root {
      --bg: #0f1117;
      --surface: #181b24;
      --border: #2a2f3d;
      --text: #e8ecf3;
      --muted: #98a2b3;
      --accent: #e11d74;
      --accent2: #7c3aed;
      --ok: #10b981;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 1020px; margin: 0 auto; padding: 24px 16px 48px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 16px;
    }
    h1 { margin: 0; font-size: 1.45rem; }
    .badge {
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      background: rgba(16, 185, 129, 0.14); color: var(--ok);
      font-size: 0.82rem; font-weight: 600; border: 1px solid rgba(16,185,129,0.35);
    }
    .links a { color: #c4b5fd; text-decoration: none; font-size: 0.9rem; margin-left: 12px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 16px;
    }
    .card h2 { margin: 0 0 10px; font-size: 1.05rem; }
    label { display: block; font-size: 0.83rem; color: var(--muted); margin: 8px 0 4px; }
    input, select {
      width: 100%; padding: 9px 10px; border-radius: 6px;
      border: 1px solid var(--border); background: #0b0d12; color: var(--text);
      font-size: 0.92rem;
    }
    button {
      margin-top: 12px; padding: 9px 14px; border: 0; border-radius: 6px;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #fff; font-weight: 600; cursor: pointer; font-size: 0.9rem;
    }
    button:hover { opacity: 0.92; }
    .results { margin-top: 14px; display: flex; flex-direction: column; gap: 8px; }
    .item {
      padding: 10px; border-radius: 7px; background: #10131a; border: 1px solid var(--border);
      font-size: 0.87rem;
    }
    .item .title { font-weight: 600; color: #fff; }
    .item .meta { color: var(--muted); font-size: 0.8rem; margin-top: 2px; }
    .item .reason { color: #f9a8d4; font-size: 0.8rem; margin-top: 4px; }
    .latency { font-size: 0.78rem; color: var(--muted); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>CineLocal — Offline On-Device Engine</h1>
        <span id="status" class="badge">Loading status...</span>
      </div>
      <div class="links">
        <a href="/docs">Swagger API (/docs)</a>
        <a href="/health">JSON Health (/health)</a>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>1. Offline Hybrid Semantic Search</h2>
        <label for="q">Natural-language query (MiniLM INT8 + FTS5 BM25)</label>
        <input id="q" value="mind bending time travel sci fi" />
        <label for="s-div">MMR Diversity (0 = relevance, 0.9 = diverse): <span id="s-div-val">0.15</span></label>
        <input id="s-div" type="range" min="0" max="0.9" step="0.05" value="0.15"
               oninput="document.getElementById('s-div-val').textContent=this.value" />
        <button onclick="runSearch()">Search Offline</button>
        <div id="search-lat" class="latency"></div>
        <div id="search-res" class="results"></div>
      </section>

      <section class="card">
        <h2>2. On-Device Two-Tower Recommendations</h2>
        <label for="liked">Liked MovieLens IDs (e.g. 2571=Matrix, 79132=Inception, 1=Toy Story)</label>
        <input id="liked" value="2571, 79132" />
        <label for="r-div">MMR Diversity: <span id="r-div-val">0.20</span></label>
        <input id="r-div" type="range" min="0" max="0.9" step="0.05" value="0.20"
               oninput="document.getElementById('r-div-val').textContent=this.value" />
        <button onclick="runRecommend()">Recommend</button>
        <div id="rec-lat" class="latency"></div>
        <div id="rec-res" class="results"></div>
      </section>

      <section class="card">
        <h2>3. Privacy-Preserving Group Watch</h2>
        <label for="u1">Member A Likes (MovieLens IDs)</label>
        <input id="u1" value="2571, 79132" />
        <label for="u2">Member B Likes (MovieLens IDs)</label>
        <input id="u2" value="1, 4886" />
        <button onclick="runGroup()">Compute Fair Group Picks</button>
        <div id="grp-lat" class="latency"></div>
        <div id="grp-res" class="results"></div>
      </section>
    </div>
  </div>

  <script>
    function parseIds(str) {
      return str.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n));
    }

    async function loadHealth() {
      const r = await fetch('/health');
      const d = await r.json();
      document.getElementById('status').textContent =
        `${d.catalog_movies} movies • ${d.quantization.toUpperCase()} ONNX • ${d.cloud_calls} cloud calls`;
    }

    async function runSearch() {
      const q = document.getElementById('q').value;
      const div = parseFloat(document.getElementById('s-div').value);
      const t0 = performance.now();
      const r = await fetch('/search', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query: q, top_k: 5, diversity: div})
      });
      const d = await r.json();
      const ms = (performance.now() - t0).toFixed(1);
      document.getElementById('search-lat').textContent = `Completed in ${ms} ms (0 cloud calls)`;
      document.getElementById('search-res').innerHTML = (d.results || []).map(m => `
        <div class="item">
          <div class="title">${m.title} (${m.year ?? 'N/A'}) — ID ${m.movie_id}</div>
          <div class="meta">${m.genres.join(', ')} • sem=${m.semantic_similarity} • ★ ${m.avg_rating}</div>
        </div>`).join('');
    }

    async function runRecommend() {
      const liked = parseIds(document.getElementById('liked').value);
      const div = parseFloat(document.getElementById('r-div').value);
      const t0 = performance.now();
      const r = await fetch('/recommend', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({liked_movie_ids: liked, top_k: 5, diversity: div})
      });
      const d = await r.json();
      const ms = (performance.now() - t0).toFixed(1);
      document.getElementById('rec-lat').textContent = `Completed in ${ms} ms (0 cloud calls)`;
      document.getElementById('rec-res').innerHTML = (d.recommendations || []).map(m => `
        <div class="item">
          <div class="title">${m.title} (${m.year ?? 'N/A'}) — score=${m.score}</div>
          <div class="meta">${m.genres.join(', ')} • TMDB #${m.tmdb_id ?? 'N/A'}</div>
          <div class="reason">${m.explanation.summary}</div>
        </div>`).join('');
    }

    async function runGroup() {
      const m1 = parseIds(document.getElementById('u1').value);
      const m2 = parseIds(document.getElementById('u2').value);
      const t0 = performance.now();
      const r = await fetch('/group-recommend', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({member_histories: [m1, m2], top_k: 5})
      });
      const d = await r.json();
      const ms = (performance.now() - t0).toFixed(1);
      document.getElementById('grp-lat').textContent = `Completed in ${ms} ms (0 cloud calls)`;
      document.getElementById('grp-res').innerHTML = (d.group_recommendations || []).map(m => `
        <div class="item">
          <div class="title">${m.title} (${m.year ?? 'N/A'}) — group=${m.group_score}</div>
          <div class="meta">${m.genres.join(', ')} • member affinities: [${m.member_affinities.join(', ')}]</div>
        </div>`).join('');
    }

    loadHealth();
    runSearch();
    runRecommend();
    runGroup();
  </script>
</body>
</html>
"""
