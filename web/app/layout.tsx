import type { Metadata } from "next";
import { Playfair_Display, Inter } from "next/font/google";
import "./globals.css";

const playfair = Playfair_Display({
  variable: "--font-playfair",
  subsets: ["latin"],
  weight: ["400", "500", "700"],
});

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  weight: ["300", "400", "500"],
});

const SITE_URL = "https://pagespeaks.vercel.app";
const TITLE = "PageSpeaks — AI Text to Speech in Osho & Morgan Freeman's Voice";
const DESCRIPTION =
  "PageSpeaks (Page Speaks) is a free AI text-to-speech app: paste any text and hear it read aloud in fine-tuned AI voices of Osho and Morgan Freeman. Built with F5-TTS on a serverless GPU.";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  applicationName: "PageSpeaks",
  keywords: [
    "PageSpeaks",
    "PageSpeak",
    "Page Speaks",
    "AI text to speech",
    "Osho voice",
    "Osho AI voice",
    "Morgan Freeman voice",
    "Morgan Freeman AI voice",
    "voice clone",
    "F5-TTS",
  ],
  metadataBase: new URL(SITE_URL),
  alternates: { canonical: SITE_URL },
  robots: { index: true, follow: true },
  // Set GOOGLE_SITE_VERIFICATION in Vercel env vars (from Google Search Console)
  verification: process.env.GOOGLE_SITE_VERIFICATION
    ? { google: process.env.GOOGLE_SITE_VERIFICATION }
    : undefined,
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    url: SITE_URL,
    siteName: "PageSpeaks",
    images: [{ url: "/osho.png", width: 1200, height: 630 }],
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: TITLE,
    description: DESCRIPTION,
    images: ["/osho.png"],
  },
};

const JSON_LD = {
  "@context": "https://schema.org",
  "@type": "WebApplication",
  name: "PageSpeaks",
  alternateName: ["PageSpeak", "Page Speaks"],
  url: SITE_URL,
  description: DESCRIPTION,
  applicationCategory: "MultimediaApplication",
  operatingSystem: "Any (web browser)",
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${playfair.variable} ${inter.variable}`}>
      <body data-voice="osho">
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(JSON_LD) }}
        />
        {children}
      </body>
    </html>
  );
}
