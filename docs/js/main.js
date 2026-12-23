import "./currents.js";
import "./compare.js";
import "./forward.js";
import "./forecast.js";
import "./results.js";
import { $ } from "./core.js";

$("#copy").addEventListener("click", async () => {
  const button = $("#copy");
  try {
    await navigator.clipboard.writeText($("#bibtex").textContent);
    button.textContent = "Copied";
  } catch {
    getSelection().selectAllChildren($("#bibtex"));
    button.textContent = "Selected, press Ctrl+C";
  }
  setTimeout(() => (button.textContent = "Copy BibTeX"), 2000);
});
