"use strict";
function figureMatches(text, query) {
  const normalize = (value) => value.toLowerCase().replace(/[-_]/g, "");
  const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
  const haystack = normalize(text);
  return terms.every((term) => haystack.includes(term));
}

document.documentElement.classList.add("js-ready");

const menu = document.querySelector(".menu-toggle");
const navigation = document.getElementById("main-nav");
menu.addEventListener("click", () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", String(open));
  navigation.classList.toggle("is-open", open);
});
navigation.addEventListener("click", (event) => {
  if (event.target.closest("a")) {
    menu.setAttribute("aria-expanded", "false");
    navigation.classList.remove("is-open");
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    menu.setAttribute("aria-expanded", "false");
    navigation.classList.remove("is-open");
    menu.focus();
  }
});

for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", async () => {
    const text = button.dataset.copy;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const input = document.createElement("textarea");
        input.value = text;
        input.style.position = "fixed";
        input.style.opacity = "0";
        document.body.append(input);
        try {
          input.select();
          if (!document.execCommand("copy")) throw new Error("Copy unavailable");
        } finally {
          input.remove();
        }
        button.focus();
      }
      button.textContent = "Copied";
      document.getElementById("copy-status").textContent = "Command copied: " + text;
    } catch {
      button.textContent = "Select text";
      document.getElementById("copy-status").textContent = "Copy is unavailable. Select and copy the command below.";
    }
    window.setTimeout(() => { button.textContent = "Copy"; }, 2500);
  });
}

const catalog = document.querySelector("[data-figure-catalog]");
if (catalog) {
  const search = catalog.querySelector("[data-figure-search]");
  const chapter = catalog.querySelector("[data-chapter-filter]");
  const groups = [...catalog.querySelectorAll("[data-chapter-group]")];
  const initialOpen = new Map(groups.map((group) => [group, group.open]));
  const total = catalog.querySelectorAll("[data-figure-row]").length;
  const count = catalog.querySelector("[data-catalog-count]");
  const empty = catalog.querySelector("[data-catalog-empty]");

  function filterFigures() {
    let visible = 0;
    const filtering = Boolean(search.value.trim() || chapter.value);
    for (const group of groups) {
      let matches = 0;
      const rows = [...group.querySelectorAll("[data-figure-row]")];
      for (const row of rows) {
        const chapterMatches = !chapter.value || group.dataset.chapter === chapter.value;
        row.hidden = !chapterMatches || !figureMatches(row.dataset.search, search.value);
        if (!row.hidden) matches += 1;
      }
      visible += matches;
      group.hidden = matches === 0;
      group.open = filtering ? matches > 0 : initialOpen.get(group);
      group.querySelector("[data-chapter-count]").textContent = `${matches} ${matches === 1 ? "figure" : "figures"}`;
    }
    count.textContent = `${visible} of ${total} reviewed ${total === 1 ? "figure" : "figures"}`;
    empty.hidden = visible !== 0;
  }

  function clearFilters() {
    search.value = "";
    chapter.value = "";
    filterFigures();
  }

  function revealFigureHash() {
    let id;
    try { id = decodeURIComponent(window.location.hash.slice(1)); } catch { return; }
    const row = document.getElementById(id);
    if (row && catalog.contains(row) && row.matches("[data-figure-row]")) {
      clearFilters();
      row.closest("[data-chapter-group]").open = true;
      window.requestAnimationFrame(() => row.scrollIntoView({ block: "nearest" }));
    }
  }

  catalog.querySelector("[data-catalog-controls]").hidden = false;
  search.addEventListener("input", filterFigures);
  search.addEventListener("search", filterFigures);
  chapter.addEventListener("change", filterFigures);
  catalog.querySelector("[data-catalog-reset]").addEventListener("click", clearFilters);
  window.addEventListener("hashchange", revealFigureHash);
  filterFigures();
  revealFigureHash();
}
