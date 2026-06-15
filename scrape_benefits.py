import requests
from bs4 import BeautifulSoup
import os
import time
import re

# Where to save documents
SAVE_DIR = "docs"
os.makedirs(SAVE_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Main benefit pages to start from
SEED_PAGES = [
    "https://www.canada.ca/en/services/benefits/ei/ei-regular-benefit.html",
    "https://www.canada.ca/en/services/benefits/publicpensions/cpp.html",
    "https://www.canada.ca/en/services/benefits/publicpensions/cpp/old-age-security.html",
    "https://www.canada.ca/en/revenue-agency/services/child-family-benefits/canada-child-benefit-overview.html",
    "https://www.canada.ca/en/revenue-agency/services/child-family-benefits/goods-services-tax-harmonized-sales-tax-gst-hst-credit.html",
]

visited = set()
all_links = set()

def get_subpage_links(url):
    """Find links to related sub-pages on the same topic"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        
        links = set()
        # Get base path to filter related pages only
        base_path = "/".join(url.split("/")[:-1])
        
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.startswith("/en/"):
                full_url = "https://www.canada.ca" + href
            elif href.startswith("https://www.canada.ca/en/"):
                full_url = href
            else:
                continue
            
            # Only keep links related to this benefit topic
            if base_path.split("/en/")[-1].split("/")[0] in full_url:
                links.add(full_url)
        
        return links
    except Exception as e:
        print(f"Error fetching links from {url}: {e}")
        return set()


def extract_text(url):
    """Extract main content text from a canada.ca page"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        
        # canada.ca main content is usually inside <main>
        main = soup.find("main")
        if not main:
            main = soup.find("div", {"id": "wb-cont"})
        if not main:
            main = soup
        
        # Get title
        title = soup.find("h1")
        title_text = title.get_text(strip=True) if title else url.split("/")[-1]
        
        # Remove nav, footer, scripts
        for tag in main.find_all(["nav", "footer", "script", "style"]):
            tag.decompose()
        
        text = main.get_text(separator="\n", strip=True)
        return title_text, text
    except Exception as e:
        print(f"Error extracting {url}: {e}")
        return None, None


def safe_filename(text):
    text = re.sub(r"[^a-zA-Z0-9\- ]", "", text)
    text = text.strip().replace(" ", "-").lower()
    return text[:80]


# Step 1 — Collect all related sub-page links from each seed page
print("Collecting links...")
for seed in SEED_PAGES:
    links = get_subpage_links(seed)
    links.add(seed)
    all_links.update(links)
    print(f"  {seed} -> found {len(links)} related links")
    time.sleep(1)

print(f"\nTotal unique pages to download: {len(all_links)}")

# Step 2 — Download and save each page as text
saved = 0
for url in all_links:
    if url in visited:
        continue
    visited.add(url)
    
    title, text = extract_text(url)
    if not text or len(text) < 200:
        continue
    
    filename = safe_filename(title) + ".txt"
    filepath = os.path.join(SAVE_DIR, filename)
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"SOURCE: {url}\n")
        f.write(f"TITLE: {title}\n\n")
        f.write(text)
    
    saved += 1
    print(f"Saved ({saved}): {filename}")
    time.sleep(1)  # be polite to the server

print(f"\nDone! Saved {saved} documents to {SAVE_DIR}/")