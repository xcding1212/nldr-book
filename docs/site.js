"use strict";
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
