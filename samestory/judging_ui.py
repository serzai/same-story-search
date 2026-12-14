"""Renders the offline, keyboard-accessible SameStory annotation form."""

import json


def render(pool_id: str, name: str, tasks: list[dict]) -> str:
    """Embeds shuffled candidates without exposing methods, ranks or scores."""
    data = {"pool": pool_id, "name": name, "tasks": tasks}
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return _PAGE.replace("__POOL__", payload)


_PAGE = r"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline';
               style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>SameStory — слепая разметка</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#f7f3e8;--accent:#f6cb74;--muted:#bbb8ae;
  --line:#393934;font:100%/1.5 system-ui,sans-serif}
body{margin:0;background:#151513;color:var(--ink);font-variant-numeric:tabular-nums}
::selection{background:var(--accent);color:#151513}
header,main{max-width:51rem;margin:auto;padding:1.2rem}
header,.row,.tools{display:flex;align-items:center;gap:.65rem;flex-wrap:wrap}
header{border-bottom:1px solid var(--line);justify-content:space-between}
strong{font-size:1.24rem;letter-spacing:-.03em}
strong b{color:var(--accent)}
.row{justify-content:space-between;margin-bottom:.6rem}
small,.row,aside,details{color:var(--muted);font-size:.92rem}
button,select{border:1px solid var(--line);border-radius:.58rem;
  padding:.62rem .8rem;background:#222220;color:inherit;font:inherit;
  min-height:44px;cursor:pointer;touch-action:manipulation}
button:hover:enabled,select:hover{border-color:var(--accent)}
button:disabled{opacity:.42;cursor:default}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
#save{background:var(--accent);color:#211803;font-weight:650}
progress{width:100%;height:.38rem;accent-color:var(--accent);display:block}
h1{font-size:1.45rem;font-weight:520;line-height:1.36;letter-spacing:-.02em;
  max-width:42rem;margin:.5rem 0 1.4rem;text-wrap:pretty}
h2{font-size:1.36rem;line-height:1.25;margin:0 0 .4rem;letter-spacing:-.02em}
section{padding:1.5rem 0;border-top:1px solid var(--line)}
#plot{max-width:65ch;font:1.22rem/1.55 Georgia,serif;
  margin:.85rem 0 0;color:#e5e1d6}
#movie,#plot,#prompt{overflow-wrap:anywhere}
#prompt{margin-top:1.5rem}
#choices{display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem}
#choices button{text-align:left;padding:.9rem;line-height:1.32}
kbd{font:650 1.05rem system-ui;display:block;color:var(--accent);
  margin-bottom:.45rem}
button[aria-pressed=true]{border-color:var(--accent);background:#403725}
#move{margin-top:.85rem}
#status{color:var(--accent);margin-bottom:.4rem}
details{border-top:1px solid var(--line);padding:1rem 0}
summary{cursor:pointer;min-height:44px}
a{color:var(--accent)}
@media(max-width:580px){
  header,main{padding:1rem}
  h1{font-size:1.24rem}
  #choices{grid-template-columns:1fr}
  #choices button{padding:.75rem}
  kbd{display:inline-block;width:2rem;margin:0}
  #move{gap:.4rem}
  button,select{font-size:.9rem}
  #plot{font-size:1.12rem}
}
</style>
<header>
  <strong>Same<b>Story</b></strong>
  <div class="tools">
    <input id="upload" type="file" accept=".csv,text/csv" hidden>
    <button id="load">Импорт CSV</button>
    <button id="save">Скачать оценки</button>
  </div>
</header>
<main>
  <div class="row">
    <select id="jump" aria-label="Перейти к запросу"></select>
    <span id="count"></span>
  </div>
  <progress id="done" aria-label="Оценено"></progress>
  <aside id="prompt"></aside>
  <h1 id="query"></h1>
  <section aria-live="polite" aria-atomic="true">
    <h2 id="movie"></h2>
    <small id="meta"></small>
    <p id="plot" lang="en"></p>
  </section>
  <div id="choices" role="group" aria-label="Оценка соответствия">
    <button><kbd>0</kbd>Не подходит</button>
    <button><kbd>1</kbd>Отдельные мотивы</button>
    <button><kbd>2</kbd>Совпадает сюжет</button>
  </div>
  <div class="row" id="move">
    <button id="prev">Назад</button>
    <button id="next">Вперёд</button>
    <button id="todo">К пропуску</button>
  </div>
  <aside id="status" role="status"></aside>
  <aside id="storage">Оценки сохраняются в этом браузере.
    Перед перерывом скачайте CSV.</aside>
  <details>
    <summary>Как оценивать и продолжать работу</summary>
    <p>Оценивайте описание относительно текста запроса. Для запросов
    с исходным фильмом ищите общий ход событий в другой истории.
    Смена жанра допустима. Учитывайте явные ограничения в запросе.</p>
    <p>0 — у сюжета нет содержательной связи с запросом.
    1 — совпадает отдельный мотив, место или цель.
    2 — совпадают основной конфликт и развитие событий.</p>
    <p>Клавиши 0, 1, 2 ставят оценку и открывают следующий пропуск.
    Стрелки переключают фильмы. Чтобы исправить оценку, вернитесь
    назад и выберите другую. Уже заполненные строки можно заменить.</p>
    <p>Скачайте CSV и загрузите через «Импорт CSV» в такую же форму.
    Оставляйте сомнительные пары без оценки до повторного просмотра.
    Перед итоговым расчётом заполните все пропуски.</p>
  </details>
</main>
<script type="application/json" id="pack">__POOL__</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const {pool, name: formName, tasks} = JSON.parse(byId("pack").textContent);
const key = pool + "." + formName;
const pairs = tasks.flatMap(task => task.items.map((movie, index) => ({
  task, movie, index, id: task.query_id + "," + movie.id
})));
const ids = new Set(pairs.map(p => p.id));
const buttons = [...byId("choices").children];
const grades = new Map();
const header = "pool_id,query_id,id,grade";
let current = 0;
const note = message => byId("status").textContent = message;
function warning(){
  byId("storage").textContent =
    "Автосохранение недоступно. Скачайте CSV перед закрытием.";
}
function persist(){
  try { localStorage.setItem(key, JSON.stringify([...grades])); }
  catch { warning(); }
}
function emptyIndex(start){
  for(let offset = 0; offset < pairs.length; offset++){
    const i = (start + offset) % pairs.length;
    if(!grades.has(pairs[i].id)) return i;
  }
  return -1;
}
function show(index){
  current = Math.max(0, Math.min(index, pairs.length - 1));
  const {task, movie, id, index: n} = pairs[current];
  byId("count").textContent = "Оценено " + grades.size + " из " + pairs.length;
  byId("done").max = pairs.length;
  byId("done").value = grades.size;
  byId("jump").value = String(task.query_id);
  byId("prompt").textContent = (task.source_title ?
    "По мотивам «" + task.source_title + "»" : "Свободный запрос") +
    " · Фильм " + (n+1) + " из " + task.items.length;
  byId("query").textContent = task.text;
  byId("movie").textContent = movie.title;
  byId("meta").textContent = [movie.year, movie.genres].filter(Boolean)
    .join(" · ");
  byId("plot").textContent = movie.overview;
  byId("prev").disabled = current === 0;
  byId("next").disabled = current === pairs.length-1;
  byId("todo").disabled = grades.size === pairs.length;
  buttons.forEach((b,i) => b.setAttribute("aria-pressed",
    String(grades.get(id) === i)));
  note(grades.size === pairs.length ?
    "Всё готово. Скачайте оценки и передайте CSV для расчёта." : "");
}
function grade(value){
  grades.set(pairs[current].id, value);
  persist();
  const next = emptyIndex(current+1);
  show(next < 0 ? current : next);
  if(matchMedia("(max-width:580px)").matches) window.scrollTo(0,0);
}
function jump(){
  const q = Number(byId("jump").value);
  const first = pairs.findIndex(p => p.task.query_id === q);
  const empty = pairs.findIndex(p => p.task.query_id === q &&
    !grades.has(p.id));
  show(empty < 0 ? first : empty);
}
tasks.forEach(task => byId("jump").add(
  new Option("Запрос " + task.query_id, task.query_id)));
byId("jump").onchange = jump;
buttons.forEach((b,i) => b.onclick = () => grade(i));
byId("prev").onclick = () => show(current-1);
byId("next").onclick = () => show(current+1);
byId("todo").onclick = () => show(emptyIndex(current+1));
document.addEventListener("keydown", event => {
  if(event.ctrlKey || event.metaKey || event.altKey || event.repeat ||
    event.target.matches("input,select,textarea")) return;
  if(/^[012]$/.test(event.key)) grade(Number(event.key));
  if(event.key === "ArrowLeft") show(current-1);
  if(event.key === "ArrowRight") show(current+1);
});
byId("save").onclick = () => {
  const csv = pairs.map(p => [pool,p.id,grades.get(p.id) ?? ""].join(","));
  const file = new Blob([[header,...csv,""].join("\r\n")],
    {type:"text/csv;charset=utf-8"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = formName + "-" + pool + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
byId("load").onclick = () => byId("upload").click();
byId("upload").onchange = async event => {
  const file = event.target.files[0];
  if(!file) return;
  try {
    const rows = (await file.text()).trim().split(/\r?\n/);
    const seen = new Set();
    const update = new Map();
    if(rows.shift() !== header) throw Error();
    for(const row of rows){
      const [tag,q,m,g,...extra] = row.split(",");
      const id = q + "," + m;
      if(tag !== pool || !ids.has(id) || seen.has(id) || extra.length ||
        !/^[012]?$/.test(g)) throw Error();
      seen.add(id);
      if(g !== "") update.set(id, Number(g));
    }
    if(seen.size !== ids.size) throw Error();
    const conflict = [...update].some(([id,g]) =>
      grades.has(id) && grades.get(id) !== g);
    if(conflict && !confirm("Заменить несовпадающие оценки из CSV?")) return;
    update.forEach((g,id) => grades.set(id,g));
    persist();
    show(emptyIndex(0));
    if(grades.size < pairs.length) note("Оценки загружены.");
  } catch {
    note("CSV не подходит. Выберите экспорт из этой же формы и части.");
  } finally { event.target.value = ""; }
};
try{
  const saved = JSON.parse(localStorage.getItem(key) || "[]");
  for(const [id,g] of saved){
    if(ids.has(id) && [0,1,2].includes(g)) grades.set(id,g);
  }
} catch { warning(); }
show(emptyIndex(0));
</script>
</html>
"""
