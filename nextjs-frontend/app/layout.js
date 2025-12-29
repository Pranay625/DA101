export const metadata = {
  title: 'Diabetes Risk Analyzer',
  description: 'AI-powered diabetes risk assessment',
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
