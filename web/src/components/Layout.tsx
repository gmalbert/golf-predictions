import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { NavLink, Outlet } from "react-router-dom";
import { Icon, type IconName } from "./icons";

const NAV: Array<{ to: string; label: string; icon: IconName; end?: boolean }> = [
  { to: "/", label: "Tournament Predictions", icon: "predictions", end: true },
  { to: "/live", label: "Live Leaderboard", icon: "live" },
  { to: "/analytics", label: "Player & Course", icon: "player" },
  { to: "/features", label: "Player Stats & Features", icon: "search" },
  { to: "/performance", label: "Performance & Futures", icon: "performance" },
  { to: "/dictionary", label: "Data Dictionary", icon: "list" },
];

export function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <img src="/logo.png" alt="Fairway Oracle" className="brand-logo" />
          <div>
            <div className="brand-name">Fairway Oracle</div>
            <div className="brand-tagline">PGA prediction analytics</div>
          </div>
        </div>
        <button className="mobile-close" onClick={() => setMobileOpen(false)} aria-label="Close navigation">
          <Icon name="close" size={18} />
        </button>
        <nav className="side-nav" aria-label="Primary">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              <Icon name={item.icon} size={18} className="nav-icon" />
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div id="sidebar-slot" className="sidebar-slot" />
      </aside>
      <div className="mobile-bar">
        <button className="mobile-menu" onClick={() => setMobileOpen((open) => !open)} aria-label="Open navigation">
          <Icon name="menu" size={18} />
        </button>
        <span className="mobile-title">Fairway Oracle</span>
      </div>
      <main id="main-content" className="main">
        <Outlet />
        <Footer />
      </main>
    </div>
  );
}

export function SidebarPortal({ children }: { children: ReactNode }) {
  const [target, setTarget] = useState<HTMLElement | null>(null);
  useEffect(() => {
    setTarget(document.getElementById("sidebar-slot"));
  }, []);
  if (!target) return null;
  return createPortal(children, target);
}

export function Footer() {
  return (
    <footer className="site-footer">
      <p>
        Powered by{" "}
        <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">
          Betting Oracle
        </a>
      </p>
      <p className="footer-sub">Sports Prediction Analytics</p>
      <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">
        <img
          src="https://raw.githubusercontent.com/gmalbert/betting-oracle/main/data_files/logo.png"
          alt="Betting Oracle Logo"
          className="footer-logo"
          onError={(event) => {
            event.currentTarget.src = "/logo.png";
          }}
        />
      </a>
    </footer>
  );
}

export function useDocumentTitle(title: string) {
  useEffect(() => {
    document.title = `${title} | Fairway Oracle`;
  }, [title]);
}
