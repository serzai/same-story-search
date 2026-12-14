const byId = id => document.getElementById(id);
const form = byId("search");
const query = byId("query");
const mode = byId("mode");
const different = byId("different");
const recent = byId("recent");
const genre = byId("genre");
const suggestions = byId("suggestions");
const results = byId("results");
const movies = byId("movies");
const details = byId("details");

const genreNames = {
  Action: "Боевик", Adventure: "Приключения", Animation: "Анимация",
  Comedy: "Комедия", Crime: "Криминал", Documentary: "Документальный",
  Drama: "Драма", Family: "Семейный", Fantasy: "Фэнтези", History: "История",
  Horror: "Ужасы", Music: "Музыка", Mystery: "Детектив", Romance: "Мелодрама",
  "Science Fiction": "Фантастика", "TV Movie": "Телефильм",
  Thriller: "Триллер", War: "Военный", Western: "Вестерн",
};

const examples = [
  "Ограбление в университете, где никто ничего не крадёт",
  "Двое незнакомцев встречаются в одном и том же сне",
  "Космонавт получает послание из собственного детства",
  "Герой проживает один день снова и снова, спасая друга",
];

let selectedMovie;
let previousQuery;
let searchRequest;
let loadingGenres = false;

async function get(path, params, signal) {
  const response = await fetch("api/" + path + "?" + new URLSearchParams(params), { signal });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "Поиск временно недоступен.");
  }
  return response.json();
}

function movieId() {
  const match = /^(?:(?:#|id\s*)(\d+)|(\d{5,}))$/i.exec(query.value.trim());
  return selectedMovie?.id ?? match?.[1] ?? match?.[2];
}

function nameOf(movie) {
  return movie.title_ru || movie.title;
}

function title(movie) {
  return nameOf(movie) + (movie.year ? " (" + movie.year + ")" : "");
}

function genreName(name) {
  return genreNames[name] || name;
}

async function loadGenres() {
  if (loadingGenres || genre.options.length > 1) return;
  loadingGenres = true;
  try {
    const { genres } = await get("genres");
    genres.sort((a, b) => genreName(a).localeCompare(genreName(b), "ru"));
    for (const name of genres) genre.add(new Option(genreName(name), name));
  } catch {
    byId("error").textContent = "Не удалось загрузить жанры. Попробуйте ещё раз или выберите фильм.";
  } finally {
    loadingGenres = false;
  }
}

function updateControls() {
  byId("plot-only").hidden = true;
  byId("sample").hidden = !!query.value;
  byId("clear").hidden = !query.value;
  byId("mode-label").textContent = mode.selectedOptions[0].textContent;
  different.disabled = mode.value !== "final";
  recent.disabled = different.disabled;
  if (different.disabled) different.checked = false;
  const needsGenre = different.checked && !movieId();
  byId("genre-picker").hidden = !needsGenre;
  genre.disabled = !needsGenre;
  genre.required = needsGenre;
  byId("hint").textContent = different.disabled
    ? "Выбрать жанр и отдать предпочтение новым фильмам можно в умном поиске."
    : "";
  byId("error").textContent = "";
  if (needsGenre) loadGenres();
}

function chooseMovie(movie) {
  selectedMovie = movie;
  query.value = title(movie);
  updateControls();
  form.requestSubmit();
}

let suggestTimer;
let suggestRequest;
let choices = [];
let active = -1;

function closeSuggestions() {
  clearTimeout(suggestTimer);
  suggestRequest?.abort();
  suggestions.hidden = true;
  query.setAttribute("aria-expanded", "false");
  query.removeAttribute("aria-activedescendant");
  choices = [];
  active = -1;
}

async function suggest(text) {
  const request = new AbortController();
  suggestRequest = request;
  try {
    const { movies } = await get("suggest", { q: text }, request.signal);
    if (!movies.length || request.signal.aborted) return;
    choices = movies;
    suggestions.replaceChildren(...choices.map((movie, index) => {
      const row = document.createElement("li");
      row.id = "movie-" + index;
      row.role = "option";
      row.textContent = title(movie);
      const id = document.createElement("small");
      id.textContent = "#" + movie.id;
      row.append(id);
      row.onclick = () => chooseMovie(movie);
      return row;
    }));
    suggestions.hidden = false;
    suggestions.scrollTop = 0;
    query.setAttribute("aria-expanded", "true");
  } catch {
    // Autocomplete is optional. Search still works with a plot or TMDB id.
  }
}

query.addEventListener("input", () => {
  selectedMovie = null;
  query.setCustomValidity("");
  closeSuggestions();
  updateControls();
  const text = query.value.trim();
  if (text.length >= 2 && text.length <= 100 && !text.startsWith("#")) {
    suggestTimer = setTimeout(() => suggest(text), 220);
  }
});

query.addEventListener("keydown", event => {
  if (event.isComposing || !choices.length) return;
  if (event.key === "Escape") return closeSuggestions();
  if (event.key === "Enter" && active !== -1) {
    event.preventDefault();
    chooseMovie(choices[active]);
  }
  if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
  event.preventDefault();
  const next = event.key === "ArrowDown" ? active + 1 : active - 1;
  active = next < 0 ? choices.length - 1 : next % choices.length;
  for (const [index, row] of Array.from(suggestions.children).entries()) {
    row.setAttribute("aria-selected", String(index === active));
  }
  const row = suggestions.children[active];
  query.setAttribute("aria-activedescendant", row.id);
  row.scrollIntoView({ block: "nearest" });
});

suggestions.addEventListener("mousedown", event => event.preventDefault());
query.addEventListener("blur", closeSuggestions);

function showDetails(movie, poster) {
  const cover = poster.cloneNode(true);
  const image = cover.querySelector("img");
  if (image) image.onerror = () => image.remove();
  byId("cover").replaceChildren(cover);
  byId("title").textContent = nameOf(movie);
  const original = movie.title_ru && movie.title_ru !== movie.title ? movie.title : "";
  const rating = movie.rating ? "★ " + movie.rating.toFixed(1) + " (" + movie.votes.toLocaleString("ru") + ")" : "";
  byId("meta").textContent = [original, movie.year, rating, ...movie.genres.map(genreName)].filter(Boolean).join(" · ");
  byId("overview").textContent = movie.overview;
  byId("source").textContent = "TMDB #" + movie.id;
  byId("source").href = "https://www.themoviedb.org/movie/" + movie.id;
  byId("similar").onclick = () => {
    details.close();
    chooseMovie(movie);
  };
  details.showModal();
  details.scrollTop = 0;
}

function card(movie, index) {
  const item = byId("card").content.firstElementChild.cloneNode(true);
  const poster = item.querySelector(".poster");
  poster.style.setProperty("--position", index);
  poster.firstElementChild.textContent = nameOf(movie);
  if (movie.poster_path) {
    const image = new Image();
    image.alt = "";
    image.referrerPolicy = "no-referrer";
    image.loading = "lazy";
    image.onerror = () => image.remove();
    image.src = "api/posters/" + movie.id + ".jpg";
    poster.append(image);
  }
  item.querySelector("strong").textContent = nameOf(movie);
  const rating = movie.rating ? "★ " + movie.rating.toFixed(1) : "";
  item.querySelector(".meta").textContent = [movie.year, rating, ...movie.genres.slice(0, 1).map(genreName)]
    .filter(Boolean).join(" · ");
  item.querySelector("button").onclick = () => showDetails(movie, poster);
  return item;
}

function render({ results: matches, timing, source, mode, penalty_applied, by_title }) {
  byId("plot-only").hidden = !by_title;
  byId("heading").textContent = by_title ? "По названию"
    : source ? "Похожие на «" + nameOf(source) + "»" : "Фильмы по сюжету";
  const ms = value => value.toLocaleString("ru", { maximumFractionDigits: 2 }) + " мс";
  const times = ["Кодирование " + ms(timing.encode_ms), "Поиск " + ms(timing.search_ms)];
  if (timing.rerank_ms) times.push("Переранжирование " + ms(timing.rerank_ms));
  byId("timing").textContent = by_title ? "Поиск " + ms(timing.search_ms) : times.join("  ·  ");
  if (different.checked && !penalty_applied) {
    byId("hint").textContent = "Не удалось определить исходный жанр. Показаны все совпадения.";
  }
  movies.replaceChildren(...matches.map(card));
  byId("empty").hidden = matches.length > 0;
  byId("empty").textContent = mode === "bm25"
    ? "Совпадений нет. Попробуйте слова на английском или выберите поиск по смыслу."
    : "Совпадений нет. Измените описание или выберите другой фильм.";
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const text = query.value.trim();
  if (!text) {
    query.setCustomValidity("Опишите сюжет или укажите фильм.");
    query.reportValidity();
    return;
  }
  closeSuggestions();
  query.blur();
  previousQuery = text;
  searchRequest?.abort();
  const request = new AbortController();
  searchRequest = request;
  const params = {
    mode: mode.value,
    plot_only: event.submitter === byId("plot-only"),
    different_genre: different.checked,
    prefer_recent: !recent.disabled && recent.checked,
  };
  byId("plot-only").hidden = true;
  if (movieId()) params.movie_id = movieId();
  else params.q = text;
  if (genre.required) params.exclude_genre = genre.value;

  document.body.classList.add("exploring");
  results.hidden = false;
  results.setAttribute("aria-busy", "true");
  byId("heading").textContent = "Ищем фильмы…";
  byId("timing").textContent = "";
  byId("error").textContent = "";
  byId("empty").hidden = true;
  movies.replaceChildren(...Array.from({ length: 10 }, () => document.createElement("li")));
  window.scrollTo(0, 0);
  try {
    const data = await get("search", params, request.signal);
    if (!request.signal.aborted) render(data);
  } catch (error) {
    if (request.signal.aborted) return;
    results.hidden = true;
    document.body.classList.remove("exploring");
    byId("error").textContent = error instanceof TypeError
      ? "Не удалось связаться с сервером. Повторите поиск."
      : error.message;
  } finally {
    if (!request.signal.aborted) results.removeAttribute("aria-busy");
  }
});

for (const control of [mode, different, recent, genre]) {
  control.addEventListener("change", () => {
    updateControls();
    if (query.value.trim() === previousQuery && form.checkValidity()) form.requestSubmit();
  });
}

byId("clear").onclick = () => {
  searchRequest?.abort();
  previousQuery = null;
  results.hidden = true;
  document.body.classList.remove("exploring");
  query.value = "";
  query.dispatchEvent(new Event("input"));
  query.focus();
};

byId("sample").onclick = () => {
  query.value = examples[Math.floor(Math.random() * examples.length)];
  query.dispatchEvent(new Event("input"));
  query.focus();
};
if (!("commandForElement" in HTMLButtonElement.prototype)) {
  byId("info").onclick = () => byId("about").showModal();
}

const narrow = matchMedia("(max-width: 38rem)");
const placeholder = query.placeholder;
function resizePrompt() {
  query.placeholder = narrow.matches ? "Сюжет, название или ID" : placeholder;
}
narrow.addEventListener("change", resizePrompt);
resizePrompt();
updateControls();

// The handle owns the gesture. Scrolling the film description stays native.
for (const handle of document.querySelectorAll(".grip")) {
  const sheet = handle.closest("dialog");
  let start, last;
  handle.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    handle.setPointerCapture(event.pointerId);
    start = last = event;
    sheet.style.transition = "none";
  };
  handle.onpointermove = event => {
    if (!handle.hasPointerCapture(event.pointerId)) return;
    const dy = event.clientY - start.clientY;
    sheet.style.translate = "0 " + Math.max(0, dy) + "px";
    if (event.timeStamp - last.timeStamp > 70) last = event;
  };
  handle.onpointerup = event => {
    if (!handle.hasPointerCapture(event.pointerId)) return;
    const speed = (event.clientY - last.clientY) / Math.max(1, event.timeStamp - last.timeStamp);
    if (speed > .5 || event.clientY - start.clientY > sheet.offsetHeight * .4) sheet.close();
  };
  handle.onlostpointercapture = () => {
    sheet.style.transition = "";
    sheet.style.translate = "";
  };
}
