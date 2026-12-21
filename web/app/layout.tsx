import type { Metadata } from "next";
import { Instrument_Serif, Hanken_Grotesk } from "next/font/google";
import "./globals.css";

const serif = Instrument_Serif({
  variable: "--font-serif",
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
});

const sans = Hanken_Grotesk({
  variable: "--font-sans",
  subsets: ["latin"],
  weight: ["300", "400", "500"],
});

const SITE_URL = "https://pagespeaks.vercel.app";
const TITLE = "PageSpeaks — AI Text to Speech in the Voices of Osho, Morgan Freeman & Joe Rogan";
const DESCRIPTION =
  "PageSpeaks (Page Speaks) is a free AI text-to-speech app: paste any text and hear it read aloud in fine-tuned AI voices of Osho, Morgan Freeman and Joe Rogan. Built with F5-TTS on a serverless GPU.";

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
    "Joe Rogan voice",
    "Joe Rogan AI voice",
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
    <html lang="en" className={`${serif.variable} ${sans.variable}`}>
      <body>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(JSON_LD) }}
        />
        {children}
      </body>
    </html>
  );
}
