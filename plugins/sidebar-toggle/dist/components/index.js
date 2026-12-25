import { jsx, jsxs } from "preact/jsx-runtime"

const panelIcon = (side) =>
  jsxs("svg", {
    xmlns: "http://www.w3.org/2000/svg",
    width: 18,
    height: 18,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 2,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
    children: [
      jsx("rect", { x: 3, y: 4, width: 18, height: 16, rx: 2 }),
      jsx("line", {
        x1: side === "left" ? 9 : 15,
        y1: 4,
        x2: side === "left" ? 9 : 15,
        y2: 20,
      }),
    ],
  })

const SidebarToggleComponent = () => {
  return jsxs("div", {
    class: "sidebar-toggle-group",
    role: "toolbar",
    "aria-label": "Toggle sidebars",
    children: [
      jsx("button", {
        type: "button",
        class: "sidebar-toggle sidebar-toggle-left",
        "aria-label": "Toggle left sidebar",
        "aria-pressed": "true",
        title: "Toggle Explorer",
        children: panelIcon("left"),
      }),
      jsx("button", {
        type: "button",
        class: "sidebar-toggle sidebar-toggle-right",
        "aria-label": "Toggle right sidebar",
        "aria-pressed": "true",
        title: "Toggle right panel",
        children: panelIcon("right"),
      }),
    ],
  })
}

SidebarToggleComponent.css = `
.sidebar-toggle-group {
  display: flex;
  gap: 0.4rem;
  justify-content: flex-end;
  align-items: center;
}

button.sidebar-toggle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 1.8rem;
  height: 1.8rem;
  padding: 0;
  margin: 0;
  background: transparent;
  border: 1px solid var(--lightgray);
  border-radius: 6px;
  color: var(--darkgray);
  cursor: pointer;
  transition:
    color 0.2s ease,
    border-color 0.2s ease,
    background-color 0.2s ease;
}
button.sidebar-toggle:hover {
  color: var(--dark);
  border-color: var(--secondary);
}
button.sidebar-toggle svg {
  width: 16px;
  height: 16px;
}
button.sidebar-toggle[aria-pressed="false"] {
  opacity: 0.45;
}

@media (max-width: 800px) {
  .sidebar-toggle-group {
    display: none;
  }
}

@media (min-width: 1200px) {
  :root[sidebar-left="off"] .page > #quartz-body {
    grid-template:
      "grid-header grid-sidebar-right"
      "grid-center grid-sidebar-right"
      "grid-footer grid-sidebar-right" / auto 320px;
  }
  :root[sidebar-left="off"] .page > #quartz-body .sidebar.left {
    display: none;
  }
  :root[sidebar-right="off"] .page > #quartz-body {
    grid-template:
      "grid-sidebar-left grid-header"
      "grid-sidebar-left grid-center"
      "grid-sidebar-left grid-footer" / 320px auto;
  }
  :root[sidebar-right="off"] .page > #quartz-body .sidebar.right {
    display: none;
  }
  :root[sidebar-left="off"][sidebar-right="off"] .page > #quartz-body {
    grid-template:
      "grid-header"
      "grid-center"
      "grid-footer" / auto;
  }
}

@media (min-width: 800px) and (max-width: 1200px) {
  :root[sidebar-left="off"] .page > #quartz-body {
    grid-template:
      "grid-header"
      "grid-center"
      "grid-sidebar-right"
      "grid-footer" / minmax(0, 1fr);
  }
  :root[sidebar-left="off"] .page > #quartz-body .sidebar.left {
    display: none;
  }
  :root[sidebar-right="off"] .page > #quartz-body .sidebar.right {
    display: none;
  }
}
`

SidebarToggleComponent.beforeDOMLoaded = `
;(() => {
  const root = document.documentElement
  try {
    root.setAttribute("sidebar-left", localStorage.getItem("sidebar-left") === "off" ? "off" : "on")
    root.setAttribute(
      "sidebar-right",
      localStorage.getItem("sidebar-right") === "off" ? "off" : "on",
    )
  } catch {
    root.setAttribute("sidebar-left", "on")
    root.setAttribute("sidebar-right", "on")
  }
})()
`

SidebarToggleComponent.afterDOMLoaded = `
;(() => {
  const root = document.documentElement
  const ready = new WeakSet()

  const sideOf = (btn) =>
    btn.classList.contains("sidebar-toggle-left") ? "sidebar-left" : "sidebar-right"

  const sync = () => {
    for (const btn of document.querySelectorAll(".sidebar-toggle")) {
      btn.setAttribute(
        "aria-pressed",
        root.getAttribute(sideOf(btn)) === "off" ? "false" : "true",
      )
    }
  }

  const toggle = (side) => {
    const next = root.getAttribute(side) === "off" ? "on" : "off"
    root.setAttribute(side, next)
    try {
      localStorage.setItem(side, next)
    } catch {}
    sync()
  }

  const setup = () => {
    for (const btn of document.querySelectorAll(".sidebar-toggle")) {
      if (ready.has(btn)) continue
      ready.add(btn)
      const side = sideOf(btn)
      const onClick = () => toggle(side)
      btn.addEventListener("click", onClick)
      if (typeof window.addCleanup === "function") {
        window.addCleanup(() => {
          btn.removeEventListener("click", onClick)
          ready.delete(btn)
        })
      }
    }
    if (root.getAttribute("sidebar-left") === null) root.setAttribute("sidebar-left", "on")
    if (root.getAttribute("sidebar-right") === null) root.setAttribute("sidebar-right", "on")
    sync()
  }

  document.addEventListener("nav", setup)
  document.addEventListener("render", setup)
})()
`

const SidebarToggle = () => SidebarToggleComponent

export { SidebarToggle }
