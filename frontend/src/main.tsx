import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Overview,
  Analysis,
  Intelligence,
  Performance,
  Tournament,
  Architecture,
} from "./pages";
import { Race } from "./race";
import "./style.css";
const routes = [
  ["overview", "Overview", Overview],
  ["dataset", "Telemetry", Analysis],
  ["drivers", "Drivers", Intelligence],
  ["models", "Models", Performance],
  ["race", "Human vs AI", Race],
  ["tournament", "Tournament", Tournament],
  ["architecture", "Architecture", Architecture],
] as const;
function App() {
  const [hash, set] = useState(location.hash.slice(1));
  const current = routes.find((r) => r[0] === hash) || routes[0],
    Page = current[2];
  useEffect(() => {
    const change = () => {
      set(location.hash.slice(1));
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  useEffect(() => {
    document.title = current[1] + " · PlayerClone AI";
  }, [current]);
  return (
    <>
      <header className="mast">
        <div>
          <a className="brand" href="#overview">
            <i />
            PlayerClone <b>AI</b>
          </a>
          <span className="lab">/ RACE LAB</span>
        </div>
        <a className="racejump" href="#race">
          <em /> Race control ↗
        </a>
      </header>
      <nav aria-label="Main navigation">
        {routes.map(([key, title], i) => (
          <a
            href={"#" + key}
            key={key}
            aria-current={key === current[0] ? "page" : undefined}
          >
            <small>0{i + 1}</small>
            {title}
          </a>
        ))}
      </nav>
      <main>
        <Page />
      </main>
      <footer>
        <a href="#overview" className="brand">
          <i />
          PlayerClone <b>AI</b>
        </a>
        <span>Synthetic telemetry · Local race lab</span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
