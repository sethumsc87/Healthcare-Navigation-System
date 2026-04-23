import "./globals.css";

export const metadata = {
  title: "Healthcare Assistant",
  description: "Policy-grounded QA with citations"
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
