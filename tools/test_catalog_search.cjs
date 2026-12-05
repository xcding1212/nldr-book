"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const control = { addEventListener() {} };
const context = vm.createContext({
  document: {
    documentElement: { classList: { add() {} } },
    querySelector(selector) { return selector === "[data-figure-catalog]" ? null : control; },
    querySelectorAll() { return []; },
    getElementById() { return control; },
    addEventListener() {},
  },
});
vm.runInContext(fs.readFileSync(path.join(__dirname, "../docs/site.js"), "utf8"), context);
const matches = context.figureMatches;

test("empty searches include every figure", () => assert.equal(matches("PCA PBMC", "  "), true));
test("figure numbers remain searchable", () => assert.equal(matches("Figure 1.2 PBMC", "1.2"), true));
test("matching ignores case and t-SNE hyphen differences", () => assert.equal(matches("PCA t-SNE PBMC", "TSNE"), true));
test("multiple search words must all match", () => assert.equal(matches("PCA single-cell PBMC", "single cell PCA"), true));
test("unmatched search words do not broaden the result", () => assert.equal(matches("PCA PBMC", "PCA Swiss"), false));
test("irrelevant topics have no matches", () => assert.equal(matches("Swiss roll PCA", "PBMC"), false));

function makeCatalog() {
  const makeControl = (value = "") => ({
    value, hidden: false, listeners: {},
    addEventListener(event, callback) { this.listeners[event] = callback; },
    fire(event) { this.listeners[event](); },
  });
  const search = makeControl();
  const chapter = makeControl();
  const reset = makeControl();
  const controls = { hidden: true };
  const count = { textContent: "" };
  const empty = { hidden: true };
  const groups = [1, 2].map((number) => ({
    dataset: { chapter: String(number) }, open: number === 1, hidden: false,
    count: { textContent: "" }, rows: [],
    querySelectorAll() { return this.rows; },
    querySelector() { return this.count; },
  }));
  const topics = [["Swiss roll PCA", "PBMC t-SNE"], ["Isomap graph", "Diffusion maps"]];
  groups.forEach((group, chapterIndex) => {
    group.rows = topics[chapterIndex].map((text, index) => ({
      id: `figure-${chapterIndex + 1}-${index + 1}`, dataset: { search: text },
      hidden: false, scrolled: false,
      matches() { return true; }, closest() { return group; },
      scrollIntoView() { this.scrolled = true; },
    }));
  });
  const rows = groups.flatMap((group) => group.rows);
  const elements = {
    "[data-figure-search]": search, "[data-chapter-filter]": chapter,
    "[data-catalog-reset]": reset, "[data-catalog-controls]": controls,
    "[data-catalog-count]": count, "[data-catalog-empty]": empty,
  };
  const catalog = {
    querySelector(selector) { return elements[selector]; },
    querySelectorAll(selector) { return selector === "[data-chapter-group]" ? groups : rows; },
    contains(element) { return rows.includes(element); },
  };
  const browserWindow = {
    location: { hash: "" }, listeners: {},
    addEventListener(event, callback) { this.listeners[event] = callback; },
    requestAnimationFrame(callback) { callback(); },
  };
  const environment = vm.createContext({
    window: browserWindow,
    document: {
      documentElement: { classList: { add() {} } }, addEventListener() {},
      querySelector(selector) { return selector === "[data-figure-catalog]" ? catalog : control; },
      querySelectorAll() { return []; },
      getElementById(id) { return id === "main-nav" ? control : rows.find((row) => row.id === id); },
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../docs/site.js"), "utf8"), environment);
  return { search, chapter, reset, controls, count, empty, groups, rows, window: browserWindow };
}

test("catalog controls initialize with all rows available", () => {
  const state = makeCatalog();
  assert.equal(state.controls.hidden, false);
  assert.equal(state.count.textContent, "4 of 4 reviewed figures");
  assert.equal(state.groups[0].open, true);
  assert.equal(state.groups[1].open, false);
});

test("search opens matching chapters and updates the result count", () => {
  const state = makeCatalog();
  state.search.value = "diffusion";
  state.search.fire("input");
  assert.equal(state.count.textContent, "1 of 4 reviewed figures");
  assert.equal(state.groups[0].hidden, true);
  assert.equal(state.groups[1].open, true);
  assert.equal(state.rows[3].hidden, false);
});

test("chapter selection and search combine, with a working empty/reset state", () => {
  const state = makeCatalog();
  state.chapter.value = "2";
  state.chapter.fire("change");
  assert.equal(state.groups[0].hidden, true);
  assert.equal(state.groups[1].open, true);
  state.search.value = "PBMC";
  state.search.fire("input");
  assert.equal(state.empty.hidden, false);
  assert.equal(state.count.textContent, "0 of 4 reviewed figures");
  state.reset.fire("click");
  assert.equal(state.empty.hidden, true);
  assert.equal(state.rows.every((row) => !row.hidden), true);
});

test("old figure anchors reveal rows even after filtering", () => {
  const state = makeCatalog();
  state.search.value = "PCA";
  state.search.fire("input");
  state.window.location.hash = "#figure-2-2";
  state.window.listeners.hashchange();
  assert.equal(state.search.value, "");
  assert.equal(state.groups[1].hidden, false);
  assert.equal(state.groups[1].open, true);
  assert.equal(state.rows[3].scrolled, true);
});
