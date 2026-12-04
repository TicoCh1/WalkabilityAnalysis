"use strict";

const Glass = (() => {
  const zoomButtons = new WeakMap();

  function theme(dark) {
    document.documentElement.classList.toggle("theme-dark-root", dark);
    document.body.classList.toggle("theme-light", !dark);
    document.getElementById("dark-mode").checked = dark;
    document.dispatchEvent(new Event("atlas-theme-change"));
  }

  function setup() {
    const toggle = document.getElementById("dark-mode");
    toggle.addEventListener("change", () => theme(toggle.checked));
    theme(toggle.checked);
    for (const id of ["opacity", "map-opacity"]) {
      const slider = document.getElementById(id);
      const row = slider.closest(".control-line");
      const value = document.createElement("output");
      value.htmlFor.add(id);
      row.append(value);
      row.after(slider);
      const update = () => { value.value = slider.value + " %"; };
      slider.addEventListener("input", update);
      update();
    }
  }

  function controls(open) {
    document.getElementById("controls").hidden = !open;
  }

  function text(element, value) {
    element.textContent = value;
  }

  function zoom({ element, change, canIn, canOut }) {
    let buttons = zoomButtons.get(element);
    if (!buttons) {
      buttons = [["+", "Zoom in", 1], ["−", "Zoom out", -1]].map(([label, name, delta]) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.setAttribute("aria-label", name);
        button.addEventListener("click", () => change(delta));
        element.appendChild(button);
        return button;
      });
      zoomButtons.set(element, buttons);
    }
    buttons[0].disabled = !canIn;
    buttons[1].disabled = !canOut;
  }

  return { setup, controls, text, theme, zoom };
})();
