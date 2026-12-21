import Link from "next/link";

export default function NotFound() {
  return (
    <main className="auth">
      <div className="card" style={{ maxWidth: 440, textAlign: "center" }}>
        <h1 className="h1">404</h1>
        <p className="cap p15" style={{ margin: "8px 0 20px" }}>
          The page you requested does not exist.
        </p>
        <Link href="/overview" className="btn a">Go to Overview</Link>
      </div>
    </main>
  );
}
