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
  const makeButton = (side, label) =>
    jsxs("button", {
      type: "button",
      class: `sidebar-toggle sidebar-toggle-${side}`,
      "aria-label": label,
      "aria-pressed": "true",
      title: label,
      children: [panelIcon(side), jsx("span", { class: "sidebar-toggle-label", children: label })],
    })

  return jsxs("div", {
    class: "sidebar-toggle-group",
    role: "toolbar",
    "aria-label": "Toggle sidebars",
    children: [makeButton("left", "Toggle left panel"), makeButton("right", "Toggle right panel")],
  })
}

SidebarToggleComponent.css = `
.sidebar-toggle-group {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  padding-bottom: 0.35rem;
}

button.sidebar-toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.4rem 0.85rem;
  margin: 0;
  background-color: color-mix(in srgb, var(--lightgray) 30%, transparent);
  border: 1px solid var(--lightgray);
  border-radius: 999px;
  color: var(--darkgray);
  font-family: var(--headerFont);
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  line-height: 1;
  cursor: pointer;
  transition:
    color 0.25s ease,
    background-color 0.25s ease,
    border-color 0.25s ease,
    transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
    box-shadow 0.25s ease;
}
button.sidebar-toggle:hover {
  color: var(--dark);
  border-color: var(--secondary);
  background-color: color-mix(in srgb, var(--secondary) 12%, transparent);
  transform: translateY(-1px);
  box-shadow: 0 6px 16px -10px color-mix(in srgb, var(--secondary) 70%, transparent);
}
button.sidebar-toggle:active {
  transform: translateY(0) scale(0.97);
}
button.sidebar-toggle svg {
  width: 16px;
  height: 16px;
  flex-shrink: 0;
  transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1);
}
button.sidebar-toggle:hover svg {
  transform: scale(1.08) rotate(-3deg);
}
button.sidebar-toggle[aria-pressed="false"] {
  opacity: 0.5;
  background-color: transparent;
}
button.sidebar-toggle[aria-pressed="false"]:hover {
  opacity: 1;
}

@media (max-width: 800px) {
  .sidebar-toggle-group {
    display: none;
  }
}

.page > #quartz-body {
  transition:
    grid-template-columns 0.4s cubic-bezier(0.22, 1, 0.36, 1),
    padding-left 0.4s cubic-bezier(0.22, 1, 0.36, 1),
    padding-right 0.4s cubic-bezier(0.22, 1, 0.36, 1);
}

@media (min-width: 1200px) {
  .page > #quartz-body .sidebar {
    min-width: 0;
    overflow: hidden;
    transition:
      opacity 0.3s ease,
      transform 0.4s cubic-bezier(0.22, 1, 0.36, 1),
      padding 0.4s cubic-bezier(0.22, 1, 0.36, 1),
      visibility 0.4s;
  }

  :root[sidebar-left="off"] .page > #quartz-body {
    grid-template-columns: 0px auto 320px;
    padding-left: 2rem;
  }
  :root[sidebar-left="off"] .page > #quartz-body .sidebar.left {
    opacity: 0;
    visibility: hidden;
    transform: translateX(-16px);
    padding-left: 0;
    padding-right: 0;
    pointer-events: none;
  }

  :root[sidebar-right="off"] .page > #quartz-body {
    grid-template-columns: 320px auto 0px;
    padding-right: 2rem;
  }
  :root[sidebar-right="off"] .page > #quartz-body .sidebar.right {
    opacity: 0;
    visibility: hidden;
    transform: translateX(16px);
    padding-left: 0;
    padding-right: 0;
    pointer-events: none;
  }

  :root[sidebar-left="off"][sidebar-right="off"] .page > #quartz-body {
    grid-template-columns: 0px auto 0px;
  }
}

@media (min-width: 800px) and (max-width: 1200px) {
  .page > #quartz-body .sidebar {
    min-width: 0;
    overflow: hidden;
    transition:
      opacity 0.3s ease,
      transform 0.4s cubic-bezier(0.22, 1, 0.36, 1),
      padding 0.4s cubic-bezier(0.22, 1, 0.36, 1);
  }

  :root[sidebar-left="off"] .page > #quartz-body {
    grid-template-columns: 0px minmax(0, 1fr);
    padding-left: 2rem;
  }
  :root[sidebar-left="off"] .page > #quartz-body .sidebar.left {
    opacity: 0;
    visibility: hidden;
    transform: translateX(-16px);
    padding-left: 0;
    padding-right: 0;
    pointer-events: none;
  }

  :root[sidebar-right="off"] .page > #quartz-body {
    padding-right: 2rem;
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
