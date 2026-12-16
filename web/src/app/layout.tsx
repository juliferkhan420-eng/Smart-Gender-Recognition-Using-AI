import type { Metadata } from "next";
import { Bricolage_Grotesque, Manrope } from "next/font/google";
import "./globals.css";

const display = Bricolage_Grotesque({
  variable: "--font-display",
  subsets: ["latin"],
  weight: ["500", "600", "700"],
});

const body = Manrope({
  variable: "--font-body",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "Gender Vision AI",
  description:
    "Upload a face photo and classify gender with MobileNetV2 transfer learning — private, in-browser inference.",
  openGraph: {
    title: "Gender Vision AI",
    description: "Professional face gender classification powered by MobileNetV2.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${display.variable} ${body.variable} atmosphere antialiased`}>
        <div className="noise" aria-hidden />
        {children}
      </body>
    </html>
  );
}
