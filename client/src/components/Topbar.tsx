import ThemeToggle from "./ThemeToggle";
export default function Topbar() {
  return (<header className="top"><input className="search" placeholder="Search projects, traces, runs" aria-label="Search" /><span style={{ flex: 1 }} /><ThemeToggle />
    <span className="mk" style={{ borderRadius: 99, width: 38, height: 38, fontWeight: 600, color: "#0b0e0c" }}>AK</span></header>);
}
